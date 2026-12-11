"""Pair verification experiments with participant-disjoint calibration and evaluation."""
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import hashlib
import platform
import sklearn
import joblib
import numpy as np
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from .config import MODEL_DIR, DATA_DIR
from .features import DEFAULT_PROFILE, LEGACY_PROFILE

DECISION_PROTOCOL = "gallery_mean_v1"
AGGREGATION_METHOD = "mean"


class ModelCompatibilityError(Exception):
    """Raised when an artifact does not implement the requested decision protocol."""


def pair(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError("Feature vectors must have the same shape.")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denom) if denom else 0.0
    return np.concatenate([np.abs(a - b), a * b, [cosine]]).astype(np.float32)


def split_participants(users):
    """Return deterministic, disjoint fit/validation/test participant cohorts."""
    ordered = sorted(set(users))
    if len(ordered) < 6:
        raise ValueError(
            "At least six participants with two valid samples each are required "
            "for disjoint training, validation, and test cohorts (at least two per cohort)."
        )
    rng = np.random.default_rng(42)
    rng.shuffle(ordered)
    # Reserve at least two people each for validation and the untouched test set.
    n_train = min(max(2, round(len(ordered) * 0.6)), len(ordered) - 4)
    remaining = len(ordered) - n_train
    n_validation = max(2, remaining // 2)
    n_test = remaining - n_validation
    if n_test < 2:
        n_validation -= 2 - n_test
        n_test = 2
    return (ordered[:n_train], ordered[n_train:n_train + n_validation],
            ordered[n_train + n_validation:])


def _make_pairs(cohort, by_user):
    x, y = [], []
    for user in cohort:
        features = by_user[user]
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                x.append(pair(features[i], features[j]))
                y.append(1)
    for i, user in enumerate(cohort):
        for other in cohort[i + 1:]:
            for a in by_user[user]:
                for b in by_user[other]:
                    x.append(pair(a, b))
                    y.append(0)
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int8)


def _normalize_rows(rows):
    """Accept legacy in-memory rows and metadata-rich rows from the API layer."""
    normalized = []
    counters = {}
    for row in rows:
        if len(row) == 2:  # (user_id, vector), retained for existing unit callers
            user_id, values = row
            counters[user_id] = counters.get(user_id, 0) + 1
            sample_id, session_id, digest, sources = f"{user_id}:{counters[user_id]}", "unknown", None, None
        elif len(row) == 3:  # historical (sample_id, user_id, vector) comparison API
            sample_id, user_id, values = row
            session_id, digest, sources = "unknown", None, None
        elif len(row) == 4:  # (sample_id, user_id, session_id, vector)
            sample_id, user_id, session_id, values = row
            digest, sources = None, None
        elif len(row) == 5:  # (+ sha256 or source manifest)
            sample_id, user_id, session_id, values, digest = row
            sources = digest if isinstance(digest, (dict, list)) else None
            if sources is not None:
                digest = None
        else:
            raise ValueError("Training rows must contain 2, 3, 4, or 5 fields.")
        vector = np.asarray(values, dtype=np.float32).ravel()
        if not vector.size or not np.isfinite(vector).all():
            continue
        normalized.append({"sample_id": str(sample_id), "user_id": str(user_id),
                           "session_id": str(session_id), "feature": vector,
                           "sha256": digest, "sources": sources})
    return normalized


def _gallery_trials(model, cohort, by_user):
    """One genuine and all cross-claim impostor trials per probe, with self excluded."""
    trials = []
    for probe_user in cohort:
        for probe in by_user[probe_user]:
            for claimed_user in cohort:
                references = [r for r in by_user[claimed_user]
                              if not (claimed_user == probe_user and r["sample_id"] == probe["sample_id"])]
                if not references:
                    raise ValueError(
                        f"Gallery protocol needs at least one reference after probe exclusion; "
                        f"participant {claimed_user!r}, probe {probe['sample_id']!r} has none."
                    )
                reference_details, aggregate_score = score_gallery(model, references, probe["feature"])
                individual = [item["score"] for item in reference_details]
                raw_decisions = None
                if isinstance(model[-1], SVC):
                    raw_decisions = [float(model[-1].decision_function(model[0].transform(
                        pair(ref["feature"], probe["feature"]).reshape(1, -1)))[0]) for ref in references]
                trials.append({
                    "label": int(claimed_user == probe_user),
                    "probe_user_id": probe_user,
                    "claimed_user_id": claimed_user,
                    "probe_sample_id": probe["sample_id"],
                    "probe_session_id": probe["session_id"],
                    "reference_sample_ids": [r["sample_id"] for r in references],
                    "reference_session_ids": [r["session_id"] for r in references],
                    "reference_scores": individual,
                    "reference_score_details": reference_details,
                    "raw_decision_scores": raw_decisions,
                    "valid_reference_count": len(individual),
                    "aggregate_score": aggregate_score,
                })
    return trials


def _score_overlap(genuine, impostor, bins=20):
    """Histogram intersection in [0,1], reported as a descriptive overlap estimate."""
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    lo, hi = min(genuine.min(), impostor.min()), max(genuine.max(), impostor.max())
    if hi <= lo:
        return 1.0
    edges = np.linspace(lo, hi, bins + 1)
    gh, _ = np.histogram(genuine, edges)
    ih, _ = np.histogram(impostor, edges)
    gh = gh / max(int(gh.sum()), 1)
    ih = ih / max(int(ih.sum()), 1)
    return float(np.minimum(gh, ih).sum())


def _score_summary(labels, scores):
    labels, scores = np.asarray(labels, dtype=np.int8), np.asarray(scores, dtype=float)
    genuine, impostor = scores[labels == 1], scores[labels == 0]
    return {
        "genuine_trials": int(genuine.size), "impostor_trials": int(impostor.size),
        "unique_score_count": int(np.unique(scores).size),
        "score_min": float(scores.min()), "score_max": float(scores.max()),
        "score_std": float(scores.std()),
        "auc": float(roc_auc_score(labels, scores)),
        "score_distribution_overlap": _score_overlap(genuine, impostor),
        "genuine_scores": genuine.tolist(), "impostor_scores": impostor.tolist(),
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _feature_configuration(modality, profile, dimension):
    config = {"modality": modality, "profile": profile, "feature_dimension": int(dimension)}
    if modality == "face":
        config.update({"decoder": "OpenCV grayscale decode", "detector": "Haar frontal-face cascade",
                       "detector_parameters": {"scale_factor": 1.1, "min_neighbors": 5, "min_size": [48, 48]},
                       "crop_size": [128, 128], "hog": {"orientations": 9, "pixels_per_cell": [8, 8],
                          "cells_per_block": [2, 2], "block_norm": "L2-Hys"},
                       "lbp": {"points": 8, "radius": 1, "method": "uniform", "histogram_bins": 10}})
    elif modality == "voice":
        config.update({"sample_rate_hz": 16000, "mfcc_count": 20, "frame_length_samples": 512,
                       "hop_length_samples": 160, "summary": "MFCC/delta mean and standard deviation plus ZCR/RMS statistics"})
    elif modality == "fingerprint":
        config.update({"resize": [192, 192], "gabor_orientations_degrees": [0, 45, 90, 135],
                       "descriptor": "Gabor, LBP, ridge-frequency, minutiae-pair and quality summary"})
    elif modality == "fusion":
        config.update({"fusion": "L2-normalized face and voice descriptors concatenated",
                       "pairing": "same participant and capture session"})
    return config


def _positive_scores(model, x):
    """Return increasing genuine-match scores in [0,1] for either classifier."""
    classifier = model[-1]
    if isinstance(classifier, SVC) and classifier.probability:
        # Preserve the score contract of already-saved legacy artifacts.
        classes = list(classifier.classes_)
        return np.asarray(model.predict_proba(x)[:, classes.index(1)], dtype=np.float64)
    if isinstance(classifier, SVC):
        # SVC's sigmoid is only a monotonic score transform, not a probability
        # calibration. Avoid probability=True's internal pair-level CV, which is
        # unstable on the small pair sets typical of this research prototype.
        return expit(np.asarray(model.decision_function(x), dtype=np.float64))
    classes = list(classifier.classes_)
    genuine_index = classes.index(1)
    return np.asarray(model.predict_proba(x)[:, genuine_index], dtype=np.float64)


def aggregate_reference_scores(scores):
    """gallery_mean_v1 arithmetic mean; never falls back to max for an empty list."""
    values = np.asarray(list(scores), dtype=np.float64)
    if values.size == 0:
        raise ValueError("Gallery is empty: at least one valid reference is required.")
    if not np.isfinite(values).all():
        raise ValueError("Gallery contains a non-finite reference score.")
    return float(values.mean())


def is_accepted_at_threshold(score, threshold):
    """Apply the verification contract's inclusive score boundary."""
    score = float(score)
    threshold = float(threshold)
    if not np.isfinite(score) or not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Score and threshold must be finite, and threshold must be in [0, 1].")
    return bool(score >= threshold)


def exact_file_replay(probe_sha256, references):
    """Return IDs of byte-identical gallery files; this is not a liveness result."""
    if not probe_sha256:
        return []
    return [str(r["sample_id"]) for r in references
            if r.get("sha256") and r["sha256"] == probe_sha256]


def calibration_is_valid(summary):
    return bool(summary.get("unique_score_count", 0) > 1 and summary.get("auc", 0) > 0.5)


def score_gallery(model, references, probe_feature):
    """Shared inference/evaluation scoring implementation for one probe and gallery."""
    if not references:
        raise ValueError("Gallery is empty: at least one valid reference is required.")
    scores = [float(_positive_scores(model, pair(ref["feature"], probe_feature).reshape(1, -1))[0])
              for ref in references]
    details = [{"sample_id": str(ref["sample_id"]), "session_id": str(ref.get("session_id", "unknown")),
                "score": score} for ref, score in zip(references, scores)]
    return details, aggregate_reference_scores(scores)


def _threshold_rates(y, scores, threshold):
    pred = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    far = float(fp / (fp + tn)) if fp + tn else 0.0
    frr = float(fn / (fn + tp)) if fn + tp else 0.0
    return far, frr, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _select_threshold(y, scores):
    """Minimize validation HTER; ties prefer lower FAR, then stricter threshold."""
    values = np.unique(scores)
    candidates = np.concatenate([
        [np.nextafter(values[0], -np.inf)],
        (values[:-1] + values[1:]) / 2 if len(values) > 1 else np.empty(0),
        values,
        [np.nextafter(values[-1], np.inf)],
    ])
    scored = []
    for threshold in candidates:
        far, frr, _ = _threshold_rates(y, scores, float(threshold))
        scored.append(((far + frr) / 2, far, -float(threshold), float(threshold), far, frr))
    _, _, _, threshold, far, frr = min(scored)
    return threshold, far, frr, len(candidates)


def _curve(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    fnr = 1 - tpr
    difference = fnr - fpr
    crossing = np.flatnonzero(difference == 0)
    if len(crossing):
        idx = int(crossing[0])
        eer = float((fpr[idx] + fnr[idx]) / 2)
        eer_threshold = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else None
    else:
        crossings = np.flatnonzero(difference[:-1] * difference[1:] < 0)
        if len(crossings):
            idx = int(crossings[0])
            d0, d1 = float(difference[idx]), float(difference[idx + 1])
            weight = abs(d0) / (abs(d0) + abs(d1))
            eer = float(fnr[idx] + weight * (fnr[idx + 1] - fnr[idx]))
            t0, t1 = thresholds[idx], thresholds[idx + 1]
            # ROC starts at an infinite threshold; report the finite decision
            # boundary at the adjacent point and mark EER as interpolated.
            eer_threshold = float(t1 if not np.isfinite(t0) else t0 + weight * (t1 - t0))
        else:
            idx = int(np.argmin(np.abs(difference)))
            eer = float((fpr[idx] + fnr[idx]) / 2)
            eer_threshold = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else None
    return {
        "roc": [{"far": float(x), "tpr": float(yv),
                 "frr": float(1 - yv),
                 "threshold": float(t) if np.isfinite(t) else None}
                for x, yv, t in zip(fpr, tpr, thresholds)],
        "eer": eer,
        "eer_threshold": eer_threshold,
        "eer_far": eer,
        "eer_frr": eer,
    }


def train(modality: str, rows, algorithm="svm", persist=True,
          feature_profile=DEFAULT_PROFILE, validation_comparison=None, experiment_selection=None):
    """Fit pair classifier; calibrate and evaluate only with gallery-level trials.

    Every artifact is written to a unique experiment path, so existing/legacy
    artifacts and their reports are never overwritten by a new candidate.
    """
    if algorithm not in ("svm", "random_forest"):
        raise ValueError("algorithm must be svm or random_forest")
    samples = _normalize_rows(rows)
    by_user = {}
    for sample in samples:
        by_user.setdefault(sample["user_id"], []).append(sample)
    users = sorted(by_user)
    if len(users) < 6 or any(len(v) < 2 for v in by_user.values()):
        raise ValueError(
            "Need at least six participants with two valid samples each: two for fitting, "
            "two for validation threshold selection, and two untouched for evaluation."
        )
    cohorts = split_participants(users)
    if len(set(cohorts[0]) & set(cohorts[1]) | set(cohorts[0]) & set(cohorts[2]) |
            set(cohorts[1]) & set(cohorts[2])):
        raise ValueError("Participant leakage detected between train, validation, and test cohorts.")
    train_features = {u: [s["feature"] for s in by_user[u]] for u in cohorts[0]}
    x_train, y_train = _make_pairs(cohorts[0], train_features)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training cohort must produce both genuine and impostor pairs.")

    classifier = (SVC(probability=False, class_weight="balanced", random_state=42)
                  if algorithm == "svm" else
                  RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42))
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(x_train, y_train)

    val_trials = _gallery_trials(model, cohorts[1], by_user)
    y_val = np.asarray([t["label"] for t in val_trials], dtype=np.int8)
    val_scores = np.asarray([t["aggregate_score"] for t in val_trials], dtype=np.float64)
    if len(np.unique(y_val)) != 2:
        raise ValueError("Validation gallery must produce genuine and impostor trials.")
    val_summary = _score_summary(y_val, val_scores)
    val_unique = val_summary["unique_score_count"]
    calibration_valid = calibration_is_valid(val_summary)
    threshold = None
    validation_far = validation_frr = None
    threshold_count = 0
    if calibration_valid:
        threshold, validation_far, validation_frr, threshold_count = _select_threshold(y_val, val_scores)

    if calibration_valid:
        # The threshold and aggregation are frozen before any test trial is scored.
        test_trials = _gallery_trials(model, cohorts[2], by_user)
        y_test = np.asarray([t["label"] for t in test_trials], dtype=np.int8)
        test_scores = np.asarray([t["aggregate_score"] for t in test_trials], dtype=np.float64)
        test_summary = _score_summary(y_test, test_scores)
        far, frr, matrix = _threshold_rates(y_test, test_scores, threshold)
        predictions = test_scores >= threshold
        curve = _curve(y_test, test_scores)
        accuracy = float(np.mean(predictions == y_test))
    else:
        # Invalid validation calibration must not trigger evaluation-cohort scoring.
        test_trials = []
        test_summary = {"genuine_trials": 0, "impostor_trials": 0, "unique_score_count": 0,
                        "score_min": None, "score_max": None, "score_std": None, "auc": None,
                        "score_distribution_overlap": None, "genuine_scores": [], "impostor_scores": []}
        far = frr = matrix = accuracy = None
        curve = {}

    experiment_id = str(uuid4())
    participants = {"train": cohorts[0], "validation": cohorts[1], "test": cohorts[2]}
    manifest = {split: [
        {"sample_id": s["sample_id"], "participant_id": s["user_id"],
         "session_id": s["session_id"], "sha256": s["sha256"], "sources": s["sources"]}
        for user in cohort for s in by_user[user]
    ] for split, cohort in zip(("train", "validation", "test"), cohorts)}
    pair_dimension = int(2 * samples[0]["feature"].size + 1)
    result = {
        "trained": True, "experiment_id": experiment_id, "artifact_status": "candidate" if calibration_valid else "degenerate",
        "calibration_valid": bool(calibration_valid), "decision_protocol": DECISION_PROTOCOL,
        "aggregation_method": AGGREGATION_METHOD, "modality": modality, "algorithm": algorithm,
        "feature_profile": feature_profile,
        "score_direction": "higher means stronger genuine-match evidence; scores are not necessarily calibrated probabilities",
        "participants_train": len(cohorts[0]), "participants_validation": len(cohorts[1]),
        "participants_test": len(cohorts[2]), "participant_ids": participants,
        "pairs_train": int(len(y_train)), "gallery_trials_validation": int(len(y_val)),
        "gallery_trials_test": int(len(test_trials)), "pairs_validation": int(len(y_val)),
        "pairs_test": int(len(test_trials)), "genuine_trials_validation": val_summary["genuine_trials"],
        "impostor_trials_validation": val_summary["impostor_trials"],
        "genuine_trials_test": test_summary["genuine_trials"],
        "impostor_trials_test": test_summary["impostor_trials"],
        "validation": val_summary, "test": test_summary,
        "validation_threshold_candidates": int(threshold_count),
        "threshold_selection": "minimum gallery-validation HTER=(FAR+FRR)/2; ties prefer lower FAR, then higher threshold",
        "threshold": float(threshold) if threshold is not None else None,
        "validation_far_at_threshold": validation_far, "validation_frr_at_threshold": validation_frr,
        "validation_raw_decision_range": ([
            float(min(v for t in val_trials for v in t["raw_decision_scores"])),
            float(max(v for t in val_trials for v in t["raw_decision_scores"]))
        ] if algorithm == "svm" else None),
        "accuracy": accuracy, "far": far, "frr": frr, "confusion_matrix": matrix,
        "predicts_all_impostor": bool(matrix and matrix["tp"] + matrix["fp"] == 0),
        "all_validation_scores_tied": val_unique == 1,
        "all_test_scores_tied": bool(test_summary["unique_score_count"] == 1 and test_summary["genuine_trials"] + test_summary["impostor_trials"] > 0),
        "auc": test_summary["auc"], "precision": (float(matrix["tp"] / (matrix["tp"] + matrix["fp"]))
            if matrix and matrix["tp"] + matrix["fp"] else 0.0 if matrix else None),
        "recall": (float(matrix["tp"] / (matrix["tp"] + matrix["fn"]))
            if matrix and matrix["tp"] + matrix["fn"] else 0.0 if matrix else None),
        "f1": (float(2 * matrix["tp"] / (2 * matrix["tp"] + matrix["fp"] + matrix["fn"]))
            if matrix and 2 * matrix["tp"] + matrix["fp"] + matrix["fn"] else 0.0 if matrix else None),
        "eer_method": "linear interpolation between neighboring ROC points",
        **curve,
        "feature_dimension": int(samples[0]["feature"].size), "pair_feature_dimension": pair_dimension,
        "training_sample_manifest": manifest, "sample_sha256_hashes": {
            split: {s["sample_id"]: (s["sha256"] if s["sha256"] is not None else s["sources"])
                    for s in manifest[split]} for split in manifest
        },
        "feature_extraction_configuration": _feature_configuration(
            modality, feature_profile, samples[0]["feature"].size),
        "model_parameters": _jsonable(classifier.get_params(deep=False)),
        "python_version": platform.python_version(), "scikit_learn_version": sklearn.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gallery_size_policy": "Use all valid enrolled references; exclude the genuine probe by sample ID. Validation/test use the same construction. Gallery sizes are recorded per trial.",
        "validation_trials": val_trials, "test_trials": test_trials,
        "protocol": "Pair classifier fit on training participants only. Mean gallery scores and threshold calibrated on validation participants only; threshold frozen before test scoring. Participant-disjoint cohorts.",
    }
    if validation_comparison is not None:
        result["validation_comparison"] = validation_comparison
    if experiment_selection is not None:
        result["experiment_selection"] = experiment_selection
    if persist:
        path = MODEL_DIR / f"{modality}_{algorithm}_{DECISION_PROTOCOL}_{experiment_id}.joblib"
        result["model_id"] = path.stem
        result["artifact_path"] = path.name
        artifact = {
            "model": model, "threshold": result["threshold"], "result": result,
            "modality": modality,
            "feature_profile": feature_profile, "decision_protocol": DECISION_PROTOCOL,
            "aggregation_method": AGGREGATION_METHOD, "calibration_valid": calibration_valid,
            "artifact_status": result["artifact_status"], "experiment_id": experiment_id,
            "participants": participants, "training_sample_manifest": manifest,
            "model_parameters": result["model_parameters"],
            "feature_dimension": result["feature_dimension"], "pair_feature_dimension": pair_dimension,
            "created_at": result["created_at"], "python_version": result["python_version"],
            "scikit_learn_version": result["scikit_learn_version"],
            "model_id": path.stem,
        }
        joblib.dump(artifact, path)
        _write_diagnostic_report(result, DATA_DIR / "reports" / f"{path.stem}_evaluation.json")
    else:
        result["model_id"] = None
    return result


def feature_profile_for_model(modality, algorithm):
    """Compatibility helper; new verification must use load_gallery_model instead."""
    path = MODEL_DIR / f"{modality}_{algorithm}.joblib"
    if not path.exists():
        return DEFAULT_PROFILE
    artifact = joblib.load(path)
    return artifact.get("feature_profile", LEGACY_PROFILE)


def load_gallery_model(modality, algorithm, model_id=None):
    """Load only an explicitly selected or newest valid gallery_mean_v1 artifact."""
    if algorithm not in ("svm", "random_forest"):
        raise LookupError("Unknown model algorithm.")
    if model_id:
        if Path(model_id).name != model_id or model_id in (".", ".."):
            raise LookupError("Invalid model ID.")
        path = MODEL_DIR / f"{model_id}.joblib"
        if not path.exists():
            raise LookupError("Selected model artifact was not found.")
        artifact = joblib.load(path)
    else:
        paths = sorted(MODEL_DIR.glob(f"{modality}_{algorithm}_{DECISION_PROTOCOL}_*.joblib"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        artifact = None
        for path in paths:
            candidate = joblib.load(path)
            if candidate.get("decision_protocol") == DECISION_PROTOCOL and candidate.get("calibration_valid"):
                artifact = candidate
                artifact["model_id"] = path.stem
                break
        if artifact is None:
            legacy = MODEL_DIR / f"{modality}_{algorithm}.joblib"
            if legacy.exists():
                raise ModelCompatibilityError(
                    "The saved model uses the legacy pair-threshold protocol and is incompatible "
                    "with gallery_mean_v1. Train a gallery-calibrated candidate and select its model ID."
                )
            if paths:
                raise ModelCompatibilityError("No calibration-valid gallery_mean_v1 model is available.")
            raise LookupError("Model not trained. Train a gallery_mean_v1 candidate first.")
    result = artifact.get("result", {})
    if artifact.get("decision_protocol") != DECISION_PROTOCOL:
        raise ModelCompatibilityError(
            "This legacy research model was not calibrated with gallery_mean_v1 and cannot be used by the new verification endpoint."
        )
    if artifact.get("aggregation_method") != AGGREGATION_METHOD:
        raise ModelCompatibilityError("Selected artifact does not use the required mean gallery aggregation.")
    if artifact.get("result", {}).get("modality") != modality or result.get("algorithm") != algorithm:
        raise ModelCompatibilityError("Selected model modality or algorithm does not match this request.")
    if not artifact.get("calibration_valid") or artifact.get("threshold") is None:
        raise ModelCompatibilityError("This candidate is degenerate or lacks a valid gallery-calibrated threshold.")
    artifact.setdefault("model_id", model_id)
    return artifact


def list_model_artifacts():
    """Metadata-only model catalog for the UI; legacy artifacts stay visibly legacy."""
    entries = []
    for path in sorted(MODEL_DIR.glob("*.joblib")):
        try:
            artifact = joblib.load(path)
        except Exception:
            entries.append({"model_id": path.stem, "status": "unreadable", "decision_protocol": None})
            continue
        result = artifact.get("result", {})
        protocol = artifact.get("decision_protocol")
        if protocol != DECISION_PROTOCOL:
            status = "legacy"
        elif not artifact.get("calibration_valid"):
            status = "degenerate"
        else:
            status = "candidate"
        entries.append({
            "model_id": path.stem, "modality": result.get("modality", path.name.split("_")[0]),
            "algorithm": result.get("algorithm", path.stem.split("_")[-1]),
            "feature_profile": artifact.get("feature_profile", LEGACY_PROFILE),
            "decision_protocol": protocol, "aggregation_method": artifact.get("aggregation_method"),
            "calibration_valid": bool(artifact.get("calibration_valid", False)),
            "calibration_status": "valid" if artifact.get("calibration_valid") else "degenerate",
            "artifact_status": status, "threshold": artifact.get("threshold"),
            "experiment_id": artifact.get("experiment_id"),
        })
    return entries


def _validation_candidate(rows, algorithm):
    samples = _normalize_rows(rows)
    by_user = {}
    for sample in samples:
        by_user.setdefault(sample["user_id"], []).append(sample)
    users = sorted(u for u, values in by_user.items() if len(values) >= 2)
    if len(users) < 6:
        raise ValueError("Preprocessing comparisons require at least six common participants with two valid samples each.")
    cohorts = split_participants(users)
    train_features = {u: [s["feature"] for s in by_user[u]] for u in cohorts[0]}
    x_train, y_train = _make_pairs(cohorts[0], train_features)
    classifier = (SVC(probability=False, class_weight="balanced", random_state=42)
                  if algorithm == "svm" else
                  RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42))
    model = make_pipeline(StandardScaler(), classifier).fit(x_train, y_train)
    val_trials = _gallery_trials(model, cohorts[1], by_user)
    y = np.asarray([t["label"] for t in val_trials], dtype=np.int8)
    scores = np.asarray([t["aggregate_score"] for t in val_trials])
    summary = _score_summary(y, scores)
    threshold = None
    far = frr = None
    count = 0
    valid = calibration_is_valid(summary)
    if valid:
        threshold, far, frr, count = _select_threshold(y, scores)
    return {"participants_train": len(cohorts[0]), "participants_validation": len(cohorts[1]),
            "threshold": float(threshold) if threshold is not None else None,
            "threshold_candidates": count, "calibration_valid": valid,
            "validation_auc": summary["auc"], "validation_score_overlap": summary["score_distribution_overlap"],
            "validation_far": far, "validation_frr": frr,
            "validation_hter": float((far + frr) / 2) if far is not None else 1.0}


def compare_feature_profiles(modality, profile_rows, persist=True):
    """Choose preprocessing/model configuration from validation only, then test once.

    `profile_rows` maps profile names to `(sample_id, user_id, vector)` rows. The
    intersection by sample ID ensures every candidate sees the same source files.
    Only the validation-selected candidate is scored on untouched test participants.
    """
    if not profile_rows:
        raise ValueError("No preprocessing profiles were provided.")
    common_ids = None
    by_profile = {}
    for profile, rows in profile_rows.items():
        keyed = {}
        for row in rows:
            sample = _normalize_rows([row])[0]
            keyed[sample["sample_id"]] = sample
        by_profile[profile] = keyed
        common_ids = set(keyed) if common_ids is None else common_ids.intersection(keyed)
    if not common_ids:
        raise ValueError("No source samples were successfully processed by every candidate profile.")
    first = by_profile[next(iter(by_profile))]
    common_users = {first[sid]["user_id"] for sid in common_ids}
    common_users = {user for user in common_users
                    if sum(first[sid]["user_id"] == user for sid in common_ids) >= 2}
    common_ids = {sid for sid in common_ids if first[sid]["user_id"] in common_users}
    if len(common_users) < 6:
        raise ValueError("Preprocessing comparisons need six common participants with two shared valid samples each.")
    comparison = []
    candidates = []
    for profile in sorted(by_profile):
        ordered_rows = [(sid, by_profile[profile][sid]["user_id"], by_profile[profile][sid]["session_id"],
                         by_profile[profile][sid]["feature"],
                         by_profile[profile][sid]["sources"] or by_profile[profile][sid]["sha256"])
                        for sid in sorted(common_ids)]
        for algorithm in ("svm", "random_forest"):
            metrics = _validation_candidate(ordered_rows, algorithm)
            item = {"profile": profile, "algorithm": algorithm, **metrics}
            comparison.append(item)
            if metrics["calibration_valid"]:
                candidates.append((metrics["validation_hter"], metrics["validation_far"],
                                   profile, algorithm, ordered_rows))
    if not candidates:
        raise ValueError("No preprocessing/model candidate has discriminative gallery-validation scores; no test cohort was scored.")
    _, _, chosen_profile, chosen_algorithm, chosen_rows = min(candidates,
        key=lambda c: (c[0], c[1], c[2], c[3]))
    selection = {
        "criterion": "minimum validation HTER; tie-break lower validation FAR, then profile and algorithm name",
        "selected_profile": chosen_profile, "selected_algorithm": chosen_algorithm,
        "common_source_samples": len(common_ids), "common_participants": len(common_users),
        "test_evaluated_configurations": 1,
    }
    return train(modality, chosen_rows, chosen_algorithm, persist=persist,
                 feature_profile=chosen_profile, validation_comparison=comparison,
                 experiment_selection=selection)


def _write_diagnostic_report(result, json_path):
    import json
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    rows = "\n".join(
        f"| {p['threshold'] if p['threshold'] is not None else 'above max'} | {p['far']:.4f} | {p['frr']:.4f} | {p['tpr']:.4f} |"
        for p in result.get("roc", [])
    ) or "| Not available | Not available | Not available | Not available |"
    test_metrics = (f"- Accuracy: {result['accuracy']:.4f}\n- FAR: {result['far']:.4f}\n- FRR: {result['frr']:.4f}\n"
                    if result.get("accuracy") is not None else
                    "- Accuracy/FAR/FRR: not computed because validation calibration was invalid.\n")
    test_auc = f"{result['test']['auc']:.4f}" if result["test"].get("auc") is not None else "not evaluated"
    test_overlap = (f"{result['test']['score_distribution_overlap']:.4f}"
                    if result["test"].get("score_distribution_overlap") is not None else "not evaluated")
    report = f"""# {result['modality'].title()} {result['algorithm']} evaluation

Decision protocol: `{result['decision_protocol']}`; gallery aggregation: `{result['aggregation_method']}`. Artifact status: `{result['artifact_status']}`; calibration valid: `{result['calibration_valid']}`.

## Test results

- Test AUC: {test_auc}
{test_metrics}- Threshold selected on validation gallery trials: {result['threshold']}
- Genuine / impostor gallery test trials: {result['genuine_trials_test']} / {result['impostor_trials_test']}
- Test score overlap estimate: {test_overlap}
- Confusion matrix: {result['confusion_matrix']}
- Validation genuine / impostor trials: {result['genuine_trials_validation']} / {result['impostor_trials_validation']}
- Validation FAR / FRR: {result['validation_far_at_threshold']} / {result['validation_frr_at_threshold']}

## ROC and FAR/FRR curve points

| Threshold | FAR | FRR | TPR |
|---:|---:|---:|---:|
{rows}

Full gallery trials, score distributions, split manifests, and artifact metadata are in `{json_path.name}`.
"""
    json_path.with_suffix(".md").write_text(report, encoding="utf-8")


def decide(modality, algorithm, reference, query):
    artifact = load_gallery_model(modality, algorithm)
    score = float(_positive_scores(artifact["model"], pair(reference, query).reshape(1, -1))[0])
    threshold = float(artifact["threshold"])
    return score, threshold, score >= threshold

"""Fit and evaluate the single Face + ECAPA Early Fusion research SVM."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             confusion_matrix, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.services.fusion.early_fusion_service import (FACE_DIM, VOICE_DIM, FACE_PAIR_DIM,
    VOICE_PAIR_DIM, FUSED_DIM, face_pair_features, voice_pair_features, voice_template)

SEED = 20261119
EXPERIMENT_ROOT = ROOT / "data" / "experiments" / "early_fusion_cremad"
PACKAGE_ROOT = ROOT / "backend" / "ml_artifacts" / "VeriSense_EarlyFusion_CREMAD"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_index(key: str, count: int) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) % count


def select_references(actor_stems: dict[str, list[str]], eligible: dict[str, list[str]], split: str) -> dict[str, list[str]]:
    result = {}
    for actor in sorted(eligible[split]):
        stems = sorted(actor_stems[actor])
        if len(stems) < 5:
            continue
        rng = random.Random(SEED + int(actor))
        rng.shuffle(stems)
        result[actor] = sorted(stems[:4])
    return result


def _build_trials(split: str, actor_ids: list[str], references: dict[str, list[str]],
                  actor_stems: dict[str, list[str]], index: dict[str, int],
                  face: np.ndarray, voice: np.ndarray, *, train_balanced: bool) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rows: list[np.ndarray] = []
    labels: list[int] = []
    records: list[dict] = []
    actors = sorted(actor_ids)
    templates = {}
    for actor in actors:
        refs = references[actor]
        ref_indices = [index[stem] for stem in refs]
        face_template = np.mean(face[ref_indices], axis=0, dtype=np.float64).astype(np.float32)
        voice_template_value = voice_template(voice[ref_indices])
        templates[actor] = (face_template, voice_template_value)
    for probe_actor in actors:
        ref_stems = references[probe_actor]
        probes = [stem for stem in sorted(actor_stems[probe_actor]) if stem not in set(ref_stems)]
        for probe_stem in probes:
            claims = [probe_actor]
            impostors = [candidate for candidate in actors if candidate != probe_actor]
            if train_balanced:
                claims.append(impostors[stable_index(f"{SEED}:{split}:{probe_stem}:claim", len(impostors))])
            else:
                claims.extend(impostors)
            probe_index = index[probe_stem]
            for claim_actor in claims:
                y = int(claim_actor == probe_actor)
                face_template, voice_template_value = templates[claim_actor]
                f = face_pair_features(face_template, face[probe_index])
                v = voice_pair_features(voice_template_value, voice[probe_index])
                rows.append(np.concatenate((f, v), axis=1).reshape(-1))
                labels.append(y)
                records.append({"split": split, "enrollment_actor_id": claim_actor,
                    "probe_actor_id": probe_actor, "reference_stems": "|".join(references[claim_actor]),
                    "probe_stem": probe_stem, "label": y,
                    "trial_type": "genuine" if y else "impostor"})
    X = np.stack(rows).astype(np.float32) if rows else np.empty((0, FUSED_DIM), np.float32)
    y_array = np.asarray(labels, dtype=np.int8)
    if X.shape != (len(labels), FUSED_DIM) or not np.isfinite(X).all():
        raise ValueError(f"{split} fused pair matrix failed dimension/finite validation")
    if set(y_array.tolist()) != {0, 1}:
        raise ValueError(f"{split} split did not produce both genuine and impostor pairs")
    return X, y_array, records


def choose_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    unique = np.unique(scores)
    candidates = np.concatenate(([np.nextafter(unique[0], -np.inf)], unique,
                                 [np.nextafter(unique[-1], np.inf)]))
    best = None
    for threshold in candidates:
        pred = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        far = fp / max(fp + tn, 1)
        frr = fn / max(fn + tp, 1)
        hter = (far + frr) / 2
        item = (hter, far, frr, float(threshold), int(tn), int(fp), int(fn), int(tp))
        if best is None or item[:4] < best[:4]:
            best = item
    return best[3], {"hter": best[0], "far": best[1], "frr": best[2],
                     "confusion_matrix": {"tn": best[4], "fp": best[5], "fn": best[6], "tp": best[7]}}


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    far, frr = fp / max(fp + tn, 1), fn / max(fn + tp, 1)
    fpr, tpr, roc_thresholds = roc_curve(y, scores, pos_label=1)
    eer_index = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return {"trial_count": int(len(y)), "genuine_trials": int(np.sum(y == 1)),
        "impostor_trials": int(np.sum(y == 0)), "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "far": float(far), "frr": float(frr), "hter": float((far + frr) / 2),
        "eer": float((fpr[eer_index] + 1 - tpr[eer_index]) / 2),
        "eer_threshold": float(roc_thresholds[eer_index]),
        "roc_auc": float(roc_auc_score(y, scores)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty trial manifest: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _atomic_joblib(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.joblib")
    joblib.dump(value, temp, compress=3)
    os.replace(temp, path)


def train_run(feature_dir: Path, audit_path: Path, run_id: str | None = None) -> dict:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "QUALITY_AUDIT_COMPLETE_READY_FOR_TRAINING":
        raise ValueError("Quality audit did not meet eligible-identity minimums; training is blocked")
    cache_path = feature_dir / "paired_features.npz"
    metadata_path = feature_dir / "feature_metadata.json"
    if not cache_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Paired feature cache or metadata is missing")
    feature_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if feature_meta.get("paired_features_sha256") != digest(cache_path):
        raise ValueError("Feature cache checksum does not match its metadata")
    with np.load(cache_path, allow_pickle=False) as data:
        stems = data["stems"].astype(str)
        actor_ids = data["actor_ids"].astype(str)
        splits = data["splits"].astype(str)
        face = data["face_features"].astype(np.float32)
        voice = data["voice_embeddings"].astype(np.float32)
    n = len(stems)
    if (len(set(stems.tolist())) != n or face.shape != (n, FACE_DIM) or voice.shape != (n, VOICE_DIM)
            or len(actor_ids) != n or len(splits) != n or not np.isfinite(face).all() or not np.isfinite(voice).all()):
        raise ValueError("Paired feature cache has duplicate IDs, invalid dimensions, or non-finite values")
    data_split = dict(zip(stems.tolist(), splits.tolist()))
    actors_split = dict(zip(stems.tolist(), actor_ids.tolist()))
    if any(actors_split[s] not in audit["eligible_actor_ids"][data_split[s]] for s in stems):
        raise ValueError("Feature cache contains an actor outside its saved split/eligible list")
    index = {stem: i for i, stem in enumerate(stems.tolist())}
    actor_stems = {actor: sorted(stems[actor_ids == actor].tolist()) for actor in sorted(set(actor_ids.tolist()))}
    eligible = audit["eligible_actor_ids"]
    train_refs = select_references(actor_stems, eligible, "train")
    validation_refs = select_references(actor_stems, eligible, "validation")
    test_refs = select_references(actor_stems, eligible, "test")
    if min(map(len, (train_refs, validation_refs, test_refs))) == 0:
        raise ValueError("At least one partition lacks an eligible four-reference identity")
    train_ids = sorted(train_refs)
    val_ids, test_ids = sorted(validation_refs), sorted(test_refs)
    if set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise ValueError("Actor identity leakage between splits")
    train_X, train_y, train_rows = _build_trials("train", train_ids, train_refs, actor_stems, index,
                                                  face, voice, train_balanced=True)
    val_X, val_y, val_rows = _build_trials("validation", val_ids, validation_refs, actor_stems, index,
                                            face, voice, train_balanced=False)
    test_X, test_y, test_rows = _build_trials("test", test_ids, test_refs, actor_stems, index,
                                               face, voice, train_balanced=False)
    if len(set(train_y.tolist())) != 2:
        raise ValueError("Training trials must contain both classes")

    face_scaler = StandardScaler().fit(train_X[:, :FACE_PAIR_DIM])
    voice_scaler = StandardScaler().fit(train_X[:, FACE_PAIR_DIM:])
    X_train = np.concatenate((face_scaler.transform(train_X[:, :FACE_PAIR_DIM]),
                              voice_scaler.transform(train_X[:, FACE_PAIR_DIM:])), axis=1)
    X_val = np.concatenate((face_scaler.transform(val_X[:, :FACE_PAIR_DIM]),
                            voice_scaler.transform(val_X[:, FACE_PAIR_DIM:])), axis=1)
    X_test = np.concatenate((face_scaler.transform(test_X[:, :FACE_PAIR_DIM]),
                             voice_scaler.transform(test_X[:, FACE_PAIR_DIM:])), axis=1)
    if any(x.shape[1] != FUSED_DIM or not np.isfinite(x).all() for x in (X_train, X_val, X_test)):
        raise ValueError("Scaled fusion vectors failed finite/dimension validation")
    classifier = SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced")
    classifier.fit(X_train, train_y)
    validation_scores = classifier.decision_function(X_val)
    threshold, threshold_selection = choose_threshold(val_y, validation_scores)
    test_scores = classifier.decision_function(X_test)
    validation_metrics = metrics(val_y, validation_scores, threshold)
    test_metrics = metrics(test_y, test_scores, threshold)
    for rows, scores in ((val_rows, validation_scores), (test_rows, test_scores)):
        for row, score in zip(rows, scores):
            row["score"] = float(score)
            row["decision"] = "ACCEPT" if score >= threshold else "REJECT"
            row["threshold"] = float(threshold)
    for row in train_rows:
        row["score"] = None

    rid = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ")
    output = EXPERIMENT_ROOT / "training" / rid
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "training_trials.csv", train_rows)
    _write_csv(output / "validation_trials.csv", val_rows)
    _write_csv(output / "test_trials.csv", test_rows)
    references_json = {"seed": SEED, "split_actor_ids": {"train": train_ids, "validation": val_ids, "test": test_ids},
        "references_by_split": {"train": train_refs, "validation": validation_refs, "test": test_refs},
        "all_probes_exclude_references": True}
    (output / "enrollment_manifest.json").write_text(json.dumps(references_json, indent=2), encoding="utf-8")

    result = {"status": "TRAINED_RESEARCH_MODEL", "run_id": rid, "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "CREMA-D approved materialized paired subset", "seed": SEED,
        "split_actor_counts": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
        "split_actor_ids": {"train": train_ids, "validation": val_ids, "test": test_ids},
        "paired_samples": n, "trial_counts": {"train": {"genuine": int((train_y == 1).sum()), "impostor": int((train_y == 0).sum())},
            "validation": {"genuine": int((val_y == 1).sum()), "impostor": int((val_y == 0).sum())},
            "test": {"genuine": int((test_y == 1).sum()), "impostor": int((test_y == 0).sum())}},
        "feature_dimensions": {"face": FACE_DIM, "voice": VOICE_DIM, "face_pair": FACE_PAIR_DIM,
            "voice_pair": VOICE_PAIR_DIM, "fused_pair": FUSED_DIM},
        "configuration": {"classifier": "sklearn.svm.SVC", "kernel": "rbf", "C": 1.0,
            "gamma": "scale", "class_weight": "balanced", "face_scaler": "StandardScaler fit on training pairs only",
            "voice_scaler": "StandardScaler fit on training pairs only", "positive_label": 1,
            "positive_score_direction": "decision_function >= threshold", "threshold_selection": "minimum validation HTER, then FAR, FRR, threshold ascending"},
        "validation_threshold": threshold, "validation_threshold_selection": threshold_selection,
        "validation_metrics": validation_metrics, "test_metrics": test_metrics,
        "cremad_plan_sha256": audit["plan_sha256"], "cremad_split_sha256": audit["split_sha256"],
        "feature_cache_sha256": digest(cache_path), "quality_audit_sha256": digest(audit_path),
        "ecapa_encoder_sha256": audit["ecapa_encoder_sha256"],
        "face_extractor_source_sha256": digest(ROOT / "backend" / "app" / "features.py"),
        "research_mode": True, "production_ready": False}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    fpr, tpr, _ = roc_curve(test_y, test_scores, pos_label=1)
    fig, ax = plt.subplots(figsize=(7, 6)); ax.plot(fpr, tpr, label=f"Early Fusion AUC={test_metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray"); ax.set(xlabel="False Acceptance Rate", ylabel="True Acceptance Rate", title="CREMA-D Early Fusion — held-out test ROC"); ax.legend(); fig.tight_layout(); fig.savefig(output / "test_roc.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5)); ConfusionMatrixDisplay(confusion_matrix(test_y, test_scores >= threshold,
        labels=[0, 1], normalize=None), display_labels=["Impostor", "Genuine"]).plot(ax=ax, colorbar=False)
    ax.set_title("Early Fusion — held-out test confusion matrix"); fig.tight_layout(); fig.savefig(output / "test_confusion_matrix.png", dpi=160); plt.close(fig)

    if PACKAGE_ROOT.exists():
        raise FileExistsError(f"Refusing to overwrite existing Early Fusion package: {PACKAGE_ROOT}")
    PACKAGE_ROOT.mkdir(parents=True, exist_ok=False)
    _atomic_joblib(PACKAGE_ROOT / "early_fusion_svm.joblib", classifier)
    _atomic_joblib(PACKAGE_ROOT / "face_pair_scaler.joblib", face_scaler)
    _atomic_joblib(PACKAGE_ROOT / "voice_pair_scaler.joblib", voice_scaler)
    config = {"model_version": f"verisense-early-fusion-cremad-{rid}", "face_extractor": "improved_v2",
        "face_dimension": FACE_DIM, "voice_extractor": "frozen SpeechBrain ECAPA-TDNN",
        "voice_dimension": VOICE_DIM, "face_pair_dimension": FACE_PAIR_DIM,
        "voice_pair_dimension": VOICE_PAIR_DIM, "fused_dimension": FUSED_DIM,
        "feature_order": ["face_abs_difference", "face_elementwise_product", "face_cosine",
                           "voice_abs_difference", "voice_elementwise_product", "voice_cosine"],
        "threshold": threshold, "threshold_source": "validation identities only",
        "aggregation": {"face": "arithmetic mean of four improved_v2 descriptors",
                         "voice": "L2 normalize references, arithmetic mean, L2 normalize template"},
        "classifier": result["configuration"], "cremad_plan_sha256": result["cremad_plan_sha256"],
        "cremad_split_sha256": result["cremad_split_sha256"], "feature_cache_sha256": result["feature_cache_sha256"],
        "ecapa_encoder_sha256": result["ecapa_encoder_sha256"], "production_ready": False, "research_mode": True}
    (PACKAGE_ROOT / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (PACKAGE_ROOT / "evaluation_metrics.json").write_text(json.dumps({"validation": validation_metrics,
        "test": test_metrics, "validation_threshold_selection": threshold_selection,
        "split_actor_counts": result["split_actor_counts"], "trial_counts": result["trial_counts"]}, indent=2), encoding="utf-8")
    hashes = {p.name: digest(p) for p in PACKAGE_ROOT.iterdir() if p.is_file()}
    (PACKAGE_ROOT / "checksums.json").write_text(json.dumps({"files": hashes}, indent=2), encoding="utf-8")
    result["model_package"] = str(PACKAGE_ROOT)
    result["model_package_sha256"] = digest(PACKAGE_ROOT / "checksums.json")
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    train_run(args.feature_dir.resolve(), args.audit.resolve(), args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

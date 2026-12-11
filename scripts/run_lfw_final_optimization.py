"""Bounded, isolated LFW face-verification optimization using saved descriptors.

This runner never writes the production database, registry, pointer, or models.
It intentionally scores the held-out test cohort only after validation choices
and thresholds are frozen, and only for the selected candidate.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.verification import pair, _positive_scores, _select_threshold, _threshold_rates, _curve
from app.lfw_research import (fit_quality_thresholds, quality_category,
                              minimum_quality_failure, group_bootstrap_ci)

SOURCE_ROOT = ROOT / "data/experiments/lfw_classical_adaptive"
SOURCE_RUN = SOURCE_ROOT / "lfw_resume_20261108T055847752536Z"
CACHE_PATH = SOURCE_ROOT / "lfw_20261108T045121280539Z/feature_cache.npy"
PRODUCTION = {
    "database": ROOT / "data/verisense.sqlite3",
    "active_pointer": ROOT / "data/models/active_face_model.json",
    "orl_model": ROOT / "data/models/deployments/orl_face_combined_svm_run_20261107T160315856420Z.joblib",
}
EXPECTED_ORL_HASH = "fdc420cbd48f8d8881fd028947546b90c198547476c45d86acb7a055a9ab25a2"
SEED_PCA = 20261114
SEED_MODELS = 42
RAM_BUDGET = 6 * 1024**3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_quality(value):
    return json.loads(value) if isinstance(value, str) else value


def preflight():
    required = [CACHE_PATH, SOURCE_RUN / "sample_manifest.csv",
                SOURCE_RUN / "identity_split.json", SOURCE_RUN / "gallery_allocation.json",
                SOURCE_RUN / "training_pair_manifest.csv", SOURCE_RUN / "comparison.json",
                SOURCE_RUN / "candidate_artifact_hashes.json", PRODUCTION["database"],
                PRODUCTION["active_pointer"], PRODUCTION["orl_model"]]
    required += [SOURCE_RUN / "models" / f"{x}_{y}.joblib"
                 for x in ("hog", "lbp", "combined") for y in ("svm", "random_forest")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required experiment artifact(s) missing: " + ", ".join(missing))
    hashes_before = {k: sha256(p) for k, p in PRODUCTION.items()}
    if hashes_before["orl_model"] != EXPECTED_ORL_HASH:
        raise RuntimeError(f"Deployed ORL model hash mismatch: {hashes_before['orl_model']}")

    cache = np.load(CACHE_PATH, mmap_mode="r", allow_pickle=False)
    rows = read_csv(SOURCE_RUN / "sample_manifest.csv")
    if cache.shape != (13233, 8110) or len(rows) != cache.shape[0]:
        raise ValueError(f"Feature cache/manifest mismatch: cache={cache.shape}, rows={len(rows)}")
    usable = np.fromiter((r["usable"].lower() == "true" for r in rows), dtype=bool)
    if int(usable.sum()) != 12155:
        raise ValueError(f"Expected 12,155 retained descriptors; found {int(usable.sum())}")
    for start in range(0, len(rows), 512):
        indices = np.flatnonzero(usable[start:start + 512]) + start
        if indices.size and (not np.isfinite(cache[indices]).all()):
            raise ValueError(f"Non-finite or invalid feature vector in cache near row {start}")
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids) or ids[0] != "lfw_000000" or ids[-1] != "lfw_013232":
        raise ValueError("Manifest sample IDs do not match the cached row ordering.")
    id_to_idx = {sid: i for i, sid in enumerate(ids)}

    split = read_json(SOURCE_RUN / "identity_split.json")
    cohorts = [set(split[k]) for k in ("train", "validation", "test")]
    if any(cohorts[i] & cohorts[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Saved participant split contains leakage.")
    if tuple(map(len, (split["train"], split["validation"], split["test"]))) != (1443, 56, 56):
        raise ValueError("Saved participant split counts differ from the documented run.")
    allocation = read_json(SOURCE_RUN / "gallery_allocation.json")
    for cohort in ("validation", "test"):
        if set(allocation[cohort]) != set(split[cohort]):
            raise ValueError(f"{cohort} gallery identities do not match split.")
        for identity, g in allocation[cohort].items():
            refs, probes = g["reference_indices"], g["probe_indices"]
            if len(refs) != 3 or len(probes) != 3 or set(refs) & set(probes):
                raise ValueError(f"Invalid reference/probe allocation for {identity}.")
            if any(rows[i]["identity_id"] != identity for i in refs + probes):
                raise ValueError(f"Sample identity mismatch in allocation for {identity}.")

    pairs = read_csv(SOURCE_RUN / "training_pair_manifest.csv")
    pair_ids = [(x["sample_a"], x["sample_b"]) for x in pairs]
    if len(pairs) != 2000 or sum(int(x["label"]) for x in pairs) != 1000:
        raise ValueError(f"Training pair manifest is not 1,000/1,000: {len(pairs)} rows")
    for row in pairs:
        if row["sample_a"] not in id_to_idx or row["sample_b"] not in id_to_idx:
            raise ValueError("Pair manifest references an unknown sample ID.")
        if rows[id_to_idx[row["sample_a"]]]["usable"].lower() != "true" or rows[id_to_idx[row["sample_b"]]]["usable"].lower() != "true":
            raise ValueError("Pair manifest references an unusable source descriptor.")
        same = rows[id_to_idx[row["sample_a"]]]["identity_id"] == rows[id_to_idx[row["sample_b"]]]["identity_id"]
        if int(row["label"]) != int(same):
            raise ValueError("Training pair label does not match source identity labels.")
    if len({tuple(sorted(pair)) for pair in pair_ids}) != len(pair_ids):
        raise ValueError("Training pair manifest contains duplicated sample comparisons.")

    expected_hashes = read_json(SOURCE_RUN / "candidate_artifact_hashes.json")
    candidate_hashes = {}
    for filename, expected in expected_hashes.items():
        path = SOURCE_RUN / "models" / filename
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"Candidate hash mismatch: {filename}: {actual}")
        artifact = joblib.load(path)
        if artifact.get("decision_protocol") != "gallery_mean_v1":
            raise ValueError(f"Candidate has unexpected protocol: {filename}")
        candidate_hashes[filename] = actual
    comparison = read_json(SOURCE_RUN / "comparison.json")
    required_candidates = {"hog_svm", "hog_random_forest", "lbp_svm", "lbp_random_forest", "combined_svm", "combined_random_forest"}
    if not required_candidates.issubset(comparison["results"]):
        raise ValueError("Saved comparison does not contain all six candidates.")
    return {
        "cache": cache, "manifest": rows, "id_to_idx": id_to_idx, "split": split,
        "allocation": allocation, "pairs": pairs, "comparison": comparison,
        "candidate_hashes": candidate_hashes, "production_hashes": hashes_before,
        "cache_hash": sha256(CACHE_PATH), "usable_count": int(usable.sum()),
    }


def feature_row(cache, index, config, pca=None, transformed_cache=None):
    row = np.asarray(cache[index], dtype=np.float32)
    if config == "hog":
        return row[:8100]
    if config == "combined":
        return row
    if config == "hog_l2_normalized":
        hog = row[:8100]
        norm = float(np.linalg.norm(hog))
        return hog / norm if norm else hog
    if config.startswith("pca"):
        if pca is None:
            raise ValueError("PCA model missing")
        projected = None if transformed_cache is None else transformed_cache.get(index)
        if projected is None:
            projected = pca.transform(row[:8100].reshape(1, -1))[0].astype(np.float32)
            if transformed_cache is not None:
                transformed_cache[index] = projected
        if config.endswith("_lbp"):
            projected = np.concatenate((projected, row[8100:8110]))
        return projected
    raise ValueError(f"Unknown descriptor configuration: {config}")


def make_training_matrix(cache, manifest, id_to_idx, pair_rows, config, pca=None, transformed_cache=None):
    dims = {"hog": 8100, "combined": 8110, "hog_l2_normalized": 8100}
    if config.startswith("pca"):
        dim = int(config.split("_")[1])
        dims[config] = dim + (10 if config.endswith("_lbp") else 0)
    dimension = dims[config]
    ia = np.fromiter((id_to_idx[x["sample_a"]] for x in pair_rows), dtype=np.int64)
    ib = np.fromiter((id_to_idx[x["sample_b"]] for x in pair_rows), dtype=np.int64)
    if config.startswith("pca"):
        unique = np.unique(np.concatenate((ia, ib)))
        projected = pca.transform(np.asarray(cache[unique, :8100], dtype=np.float32)).astype(np.float32)
        transformed_cache.update({int(index): projected[j] for j, index in enumerate(unique)})
        if config.endswith("_lbp"):
            projected = np.concatenate((projected, np.asarray(cache[unique, 8100:8110], dtype=np.float32)), axis=1)
        lookup = {int(index): j for j, index in enumerate(unique)}
        a = projected[np.fromiter((lookup[int(i)] for i in ia), dtype=np.int64)]
        b = projected[np.fromiter((lookup[int(i)] for i in ib), dtype=np.int64)]
    elif config == "hog":
        a, b = np.asarray(cache[ia, :8100], dtype=np.float32), np.asarray(cache[ib, :8100], dtype=np.float32)
    elif config == "combined":
        a, b = np.asarray(cache[ia], dtype=np.float32), np.asarray(cache[ib], dtype=np.float32)
    elif config == "hog_l2_normalized":
        a, b = np.asarray(cache[ia, :8100], dtype=np.float32), np.asarray(cache[ib, :8100], dtype=np.float32)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    else:
        raise ValueError(config)
    labels = np.fromiter((int(x["label"]) for x in pair_rows), dtype=np.int8)
    cosine = np.einsum("ij,ij->i", a, b) / np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    matrix = np.concatenate((np.abs(a - b), a * b, cosine[:, None]), axis=1).astype(np.float32)
    if matrix.shape[1] != 2 * dimension + 1 or not np.isfinite(matrix).all():
        raise ValueError(f"Pair feature dimensionality/finite check failed: {matrix.shape}")
    return matrix, labels


def load_trial_specs(path):
    specs = []
    for row in read_csv(path):
        row["reference_sample_ids"] = json.loads(row["reference_sample_ids"])
        row["quality"] = parse_quality(row["quality"])
        row["label"] = int(row["label"])
        row["query_sample_id"] = row.get("query_sample_id") or row.get("probe_sample_id")
        specs.append(row)
    return specs


def score_trials(model, specs, cache, id_to_idx, config, pca=None, transformed_cache=None):
    # Keep temporary gallery pair matrices small: 96 trials x 3 refs at a time.
    output = []
    if config.startswith("pca") and transformed_cache is not None:
        needed = {id_to_idx[t["query_sample_id"]] for t in specs}
        needed.update(id_to_idx[sid] for t in specs for sid in t["reference_sample_ids"])
        missing = sorted(needed - transformed_cache.keys())
        if missing:
            projected = pca.transform(np.asarray(cache[np.asarray(missing), :8100], dtype=np.float32)).astype(np.float32)
            transformed_cache.update({int(index): projected[j] for j, index in enumerate(missing)})
    for start in range(0, len(specs), 96):
        batch = specs[start:start + 96]
        vectors = []
        for trial in batch:
            qidx = id_to_idx[trial["query_sample_id"]]
            q = feature_row(cache, qidx, config, pca, transformed_cache)
            if qidx in [id_to_idx[sid] for sid in trial["reference_sample_ids"]]:
                raise ValueError("Probe overlaps its reference gallery.")
            for sid in trial["reference_sample_ids"]:
                ridx = id_to_idx[sid]
                vectors.append(pair(feature_row(cache, ridx, config, pca, transformed_cache), q))
        scores = score_model_pairs(model, np.asarray(vectors, dtype=np.float32)).reshape(len(batch), 3)
        for trial, indiv in zip(batch, scores):
            result = dict(trial)
            result["individual_reference_scores"] = [float(x) for x in indiv]
            result["score"] = float(np.mean(indiv))
            result["predicted"] = None
            output.append(result)
    return output


def score_model_pairs(model, pair_matrix):
    """Score the mathematically equivalent precomputed-RBF SVC research model."""
    scaled = model["scaler"].transform(pair_matrix)
    from sklearn.metrics.pairwise import rbf_kernel
    kernel = rbf_kernel(scaled, model["support_vectors_scaled"], gamma=model["gamma_value"])
    decision = kernel @ model["svc"].dual_coef_[0] + model["svc"].intercept_[0]
    from scipy.special import expit
    return expit(decision)


def fit_precomputed_svc(x_train, y_train, scaler, x_scaled, c, gamma_label, kernel_cache):
    from sklearn.metrics.pairwise import rbf_kernel
    gamma_value = (1.0 / (x_scaled.shape[1] * float(x_scaled.var()))
                   if gamma_label == "scale" else float(gamma_label))
    kernel = kernel_cache.get(gamma_label)
    if kernel is None:
        kernel = rbf_kernel(x_scaled, x_scaled, gamma=gamma_value)
        kernel_cache[gamma_label] = kernel
    svc = SVC(kernel="precomputed", C=float(c), class_weight="balanced", probability=False,
              random_state=SEED_MODELS, cache_size=1024)
    svc.fit(kernel, y_train)
    return {"scaler": scaler, "svc": svc, "gamma_value": gamma_value,
            "support_vectors_scaled": x_scaled[svc.support_].copy(),
            "model_type": "exact_precomputed_rbf_svc"}


def make_train_state(cache, manifest, id_to_idx, pair_rows, descriptor, pca_obj):
    projection_cache = {} if pca_obj is not None else None
    x, y = make_training_matrix(cache, manifest, id_to_idx, pair_rows, descriptor,
                                pca_obj, projection_cache)
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    return {"x": x, "y": y, "scaler": scaler, "scaled": scaled,
            "projection_cache": projection_cache, "pca": pca_obj, "kernels": {}}


def metrics(labels, scores, threshold):
    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    far, frr, cm = _threshold_rates(y, s, threshold)
    curve = _curve(y, s)
    return {
        "accuracy": float(accuracy_score(y, s >= threshold)),
        "precision": float(precision_score(y, s >= threshold, zero_division=0)),
        "recall": float(recall_score(y, s >= threshold, zero_division=0)),
        "f1": float(f1_score(y, s >= threshold, zero_division=0)),
        "auc": float(roc_auc_score(y, s)), "far": far, "frr": frr,
        "hter": float((far + frr) / 2), "eer": float(curve["eer"]),
        "eer_threshold_descriptive": curve["eer_threshold"], "confusion_matrix": cm,
        "genuine_trials": int(y.sum()), "impostor_trials": int(len(y) - y.sum()),
        "candidate_threshold_count": int(len(np.unique(s)) * 2 + 1),
        "unique_score_count": int(np.unique(s).size),
    }


def save_trials(path, rows, threshold):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["actual_subject_id", "claimed_identity_id", "query_sample_id", "query_sha256",
              "reference_sample_ids", "individual_reference_scores", "score", "label", "predicted",
              "quality", "quality_scalar", "quality_category", "threshold_used", "recapture_required"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = dict(row)
            decision_threshold = record.get("threshold_used")
            if decision_threshold in (None, ""):
                decision_threshold = threshold
            record["predicted"] = int(record["score"] >= float(decision_threshold))
            for key in ("reference_sample_ids", "individual_reference_scores", "quality"):
                if isinstance(record.get(key), (dict, list)):
                    record[key] = json.dumps(record[key], separators=(",", ":"))
            writer.writerow({k: record.get(k, "") for k in fields})


def truncate_pca(pca, n_components):
    obj = copy.deepcopy(pca)
    obj.n_components = int(n_components)
    for field in ("components_", "explained_variance_", "explained_variance_ratio_", "singular_values_"):
        setattr(obj, field, getattr(obj, field)[:n_components].copy())
    return obj


def training_identity_feature_indices(manifest, training_identities):
    allowed = set(training_identities)
    return [i for i, row in enumerate(manifest)
            if row["identity_id"] in allowed and row["usable"].lower() == "true"]


def main():
    start_all = time.perf_counter()
    inputs = preflight()
    resume_dir = None
    if len(sys.argv) == 3 and sys.argv[1] == "--resume":
        resume_dir = Path(sys.argv[2]).resolve()
        if ROOT / "data/experiments/lfw_classical_final" not in resume_dir.parents:
            raise ValueError("Resume directory must be inside data/experiments/lfw_classical_final.")
        run_dir = resume_dir
        run_id = run_dir.name
    elif len(sys.argv) == 1:
        run_id = "lfw_final_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = ROOT / "data/experiments/lfw_classical_final" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        for name in ("sample_manifest.csv", "identity_split.json", "gallery_allocation.json",
                     "training_pair_manifest.csv", "candidate_artifact_hashes.json"):
            shutil.copyfile(SOURCE_RUN / name, run_dir / name)
    else:
        raise ValueError("Usage: run_lfw_final_optimization.py [--resume RUN_DIRECTORY]")
    cache, manifest, id_to_idx = inputs["cache"], inputs["manifest"], inputs["id_to_idx"]
    pairs = inputs["pairs"]
    train_specs = [x for x in pairs]
    validation = load_trial_specs(SOURCE_RUN / "validation_trials_combined_svm.csv")
    test_path = SOURCE_RUN / "test_trials_combined_svm.csv"
    if len(validation) != 1848:
        raise ValueError(f"Unexpected validation trial count: {len(validation)}")

    # Materialize the unique training-identity sample matrix for deterministic PCA.
    train_identity_set = set(inputs["split"]["train"])
    train_indices = training_identity_feature_indices(manifest, train_identity_set)
    hog_fit = np.asarray(cache[np.asarray(train_indices), :8100], dtype=np.float32)
    if hog_fit.shape[0] != 5809 or not np.isfinite(hog_fit).all():
        raise ValueError(f"PCA training image matrix invalid: {hog_fit.shape}")
    estimated_pca_bytes = int(hog_fit.nbytes * 2 + 512 * 8100 * 8 * 3)
    if estimated_pca_bytes > RAM_BUDGET:
        raise MemoryError(f"PCA estimated working memory {estimated_pca_bytes} exceeds 6 GiB.")
    print(f"preflight ok; cache_sha256={inputs['cache_hash']}; PCA train matrix={hog_fit.shape}; estimated_peak<=6GiB", flush=True)

    # Fit once at maximum k on training-identity images only; smaller variants use prefixes.
    pca_started = time.perf_counter()
    pca_path = run_dir / "pca_hog_512_training_only.joblib"
    if resume_dir is not None and pca_path.is_file():
        pca_max = joblib.load(pca_path)
        del hog_fit
        pca_time = None
    else:
        pca_max = PCA(n_components=512, svd_solver="randomized", random_state=SEED_PCA,
                      iterated_power=4, n_oversamples=10)
        pca_max.fit(hog_fit)
        del hog_fit
        pca_time = time.perf_counter() - pca_started
        joblib.dump(pca_max, pca_path, compress=3)
    pca_variance = {str(k): float(pca_max.explained_variance_ratio_[:k].sum())
                    for k in (64, 128, 256, 512)}

    configs = []
    for feature in ("hog", "combined"):
        for c in (0.1, 1, 10, 100):
            for gamma in ("scale", 0.001, 0.01):
                configs.append({"key": f"{feature}_svm_C{c}_gamma{str(gamma).replace('.', 'p')}",
                                "family": feature, "descriptor": feature, "C": c, "gamma": gamma})
    for k in (64, 128, 256, 512):
        for append_lbp in (False, True):
            desc = f"pca_{k}" + ("_lbp" if append_lbp else "")
            configs.append({"key": f"{desc}_svm", "family": "pca_lbp" if append_lbp else "pca_hog",
                            "descriptor": desc, "C": 1.0, "gamma": "scale", "pca_components": k,
                            "explained_variance_ratio": pca_variance[str(k)]})
    configs.append({"key": "hog_l2_normalized_svm", "family": "hog_normalized",
                    "descriptor": "hog_l2_normalized", "C": 1.0, "gamma": "scale"})

    results = []
    family_winners = {}
    family_models = {}
    train_states = {}
    cached_progress = read_json(run_dir / "validation_progress.json") if resume_dir is not None and (run_dir / "validation_progress.json").is_file() else None
    if cached_progress and cached_progress.get("completed") == len(configs):
        results = cached_progress["results"]
        for idx, result in enumerate(results):
            rank = (result["validation"]["hter"], result["validation"]["far"],
                    result["validation"]["frr"], result["key"])
            current = family_winners.get(result["family"])
            if current is None or rank < current[0]:
                family_winners[result["family"]] = (rank, idx)
        for family, (_, idx) in family_winners.items():
            row = results[idx]
            pca_obj = truncate_pca(pca_max, row["pca_components"]) if "pca_components" in row else None
            state = make_train_state(cache, manifest, id_to_idx, train_specs, row["descriptor"], pca_obj)
            model = fit_precomputed_svc(state["x"], state["y"], state["scaler"], state["scaled"],
                                        row["C"], row["gamma"], state["kernels"])
            family_models[family] = (model, pca_obj, row)
            train_states[row["descriptor"]] = state
        print(f"resumed {len(results)} saved validation candidates; refit {len(family_models)} family winners only", flush=True)
    else:
      for position, cfg in enumerate(configs, 1):
        t0 = time.perf_counter()
        descriptor = cfg["descriptor"]
        if descriptor not in train_states:
            pca_obj = truncate_pca(pca_max, cfg["pca_components"]) if "pca_components" in cfg else None
            train_states[descriptor] = make_train_state(cache, manifest, id_to_idx,
                train_specs, descriptor, pca_obj)
        state = train_states[descriptor]
        pca_obj = state["pca"]
        max_matrix = max(int(state["x"].nbytes), 0)
        if max_matrix > RAM_BUDGET:
            raise MemoryError(f"{cfg['key']} training pair matrix exceeds 6 GiB.")
        model = fit_precomputed_svc(state["x"], state["y"], state["scaler"], state["scaled"],
                                    cfg["C"], cfg["gamma"], state["kernels"])
        scored_val = score_trials(model, validation, cache, id_to_idx, descriptor, pca_obj,
                                  state["projection_cache"])
        labels = np.asarray([x["label"] for x in scored_val], dtype=np.int8)
        scores = np.asarray([x["score"] for x in scored_val], dtype=np.float64)
        threshold, far, frr, n_thresholds = _select_threshold(labels, scores)
        met = metrics(labels, scores, threshold)
        met.update({"threshold": float(threshold), "validation_far": float(far),
                    "validation_frr": float(frr), "validation_hter": float((far + frr) / 2),
                    "candidate_threshold_count": int(n_thresholds)})
        cfg_result = {**cfg, "training_pairs": len(pairs), "training_genuine": sum(int(x["label"]) for x in pairs),
                      "training_impostor": sum(1 - int(x["label"]) for x in pairs),
                      "sample_dimension": int((x for x in [0]) and 0) if False else None,
                      "pair_dimension": int(2 * (8100 if cfg["descriptor"] in ("hog", "hog_l2_normalized") else
                          8110 if cfg["descriptor"] == "combined" else int(cfg["descriptor"].split("_")[1]) + (10 if cfg["descriptor"].endswith("_lbp") else 0)) + 1),
                      "validation": met, "elapsed_seconds": time.perf_counter() - t0,
                      "training_pair_matrix_bytes": max_matrix, "support_vectors": model["svc"].n_support_.astype(int).tolist(),
                      "estimator_implementation": "StandardScaler + mathematically equivalent precomputed RBF SVC; exact RBF kernel scoring"}
        cfg_result.pop("sample_dimension", None)
        results.append(cfg_result)
        write_json(run_dir / "validation_progress.json", {"completed": len(results),
            "total": len(configs), "results": results,
            "pca_explained_variance_ratio": pca_variance})
        winner_key = cfg["family"]
        prev = family_winners.get(winner_key)
        rank = (met["hter"], met["far"], met["frr"], cfg["key"])
        if prev is None or rank < prev[0]:
            family_winners[winner_key] = (rank, len(results) - 1)
            family_models[winner_key] = (model, pca_obj, cfg)
        print(f"validation {position}/{len(configs)} {cfg['key']}: HTER={met['hter']:.4f} FAR={met['far']:.4f} FRR={met['frr']:.4f} elapsed={cfg_result['elapsed_seconds']:.1f}s", flush=True)

    # Include prior validation results only as fixed historical context, not refit candidates.
    prior = inputs["comparison"]["results"]
    previous_combined = prior["combined_svm"]
    previous_combined_hter = float(previous_combined["validation"]["balanced"]["hter"])
    # Best new candidate by validation objective, with no test reads in this selection step.
    selected_idx = min(range(len(results)), key=lambda i: (
        results[i]["validation"]["hter"], results[i]["validation"]["far"],
        results[i]["validation"]["frr"], results[i]["key"]))
    selected = results[selected_idx]
    model, pca_obj, selected_cfg = family_models[selected["family"]]
    # family_models holds only a family winner, which can differ from global winner only if
    # the family is a named feature family. Verify candidate identity; otherwise retain it.
    if selected_cfg["key"] != selected["key"]:
        # Save/reload the exact globally selected candidate by deterministic refit on the same
        # training-only pair matrix. It is still validation-selected, and no test data is read.
        selected_state = train_states[selected["descriptor"]]
        model = fit_precomputed_svc(selected_state["x"], selected_state["y"], selected_state["scaler"],
                                    selected_state["scaled"], selected["C"], selected["gamma"],
                                    selected_state["kernels"])
    threshold = float(selected["validation"]["threshold"])
    selected_feature_cache = train_states[selected["descriptor"]]["projection_cache"]
    scored_val = score_trials(model, validation, cache, id_to_idx, selected["descriptor"], pca_obj, selected_feature_cache)
    # Validation-only global/conservative and adaptive policy review.
    conservative_candidates = []
    for t in np.unique(np.asarray([x["score"] for x in scored_val], float)):
        m = metrics([x["label"] for x in scored_val], [x["score"] for x in scored_val], float(t))
        if m["far"] <= .01:
            conservative_candidates.append((m["frr"], m["far"], float(t), m))
    conservative = min(conservative_candidates, default=None, key=lambda x: (x[0], x[1], x[2]))
    adaptive = fit_quality_thresholds(scored_val, threshold)
    cat_threshold = {k: v["threshold"] for k, v in adaptive["categories"].items()}
    adaptive_metrics = []
    for row in scored_val:
        category = quality_category(row["quality"], adaptive["quality_boundaries"])
        row_threshold = cat_threshold.get(category, threshold)
        adaptive_metrics.append((row["label"], row["score"], row_threshold))
    ay = np.asarray([r[0] for r in adaptive_metrics], int)
    ap = np.asarray([r[1] >= r[2] for r in adaptive_metrics], int)
    tn, fp, fn, tp = confusion_matrix(ay, ap, labels=[0, 1]).ravel()
    af = fp / (fp + tn) if fp + tn else 0
    ar = fn / (fn + tp) if fn + tp else 0
    adaptive_summary = {"far": float(af), "frr": float(ar), "hter": float((af + ar) / 2),
                        "accuracy": float(accuracy_score(ay, ap)),
                        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                        "threshold_policy": adaptive}
    adaptive_selected = adaptive_summary["hter"] < selected["validation"]["hter"]
    if not adaptive_selected:
        adaptive_summary["deployment_recommendation"] = "global threshold; adaptive did not lower validation HTER"
    else:
        adaptive_summary["deployment_recommendation"] = "quality categories improve validation HTER; research-only pending independent camera study"

    # Freeze all choices before opening the saved test CSV.
    frozen = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "selected_candidate": selected["key"], "selection_cohort": "validation only",
        "selection_objective": "minimum HTER, then lower FAR, then lower FRR, then deterministic key",
        "selected_validation_threshold": threshold,
        "selected_validation_metrics": selected["validation"],
        "conservative_validation_point": (None if conservative is None else {
            "threshold": conservative[2], "metrics": conservative[3]}),
        "adaptive_validation": adaptive_summary,
        "all_validation_candidates": [{"key": r["key"], "family": r["family"], "C": r["C"],
            "gamma": r["gamma"], "descriptor": r["descriptor"], "hter": r["validation"]["hter"],
            "far": r["validation"]["far"], "frr": r["validation"]["frr"],
            "auc": r["validation"]["auc"], "threshold": r["validation"]["threshold"]} for r in results],
        "historical_combined_svm_validation_hter": previous_combined_hter,
        "threshold_locked_before_test": True,
    }
    write_json(run_dir / "thresholds_frozen_before_test.json", frozen)
    write_json(run_dir / "validation_results.json", {"results": results,
        "pca_fit": {"training_identity_image_count": len(train_indices), "seed": SEED_PCA,
                    "solver": "randomized", "explained_variance_ratio": pca_variance},
        "historical_baselines": {k: {"test": v["test"]["at_frozen_threshold"] | {"auc": v["test"]["auc"]},
                                         "validation": v.get("validation")}
                                  for k, v in prior.items()}})

    # Save one best validation candidate per family and the globally selected model.
    # Avoid writing all 24 large support-vector matrices.
    artifact_index = {}
    winners_to_save = {family_winners[f][1] for f in family_winners}
    winners_to_save.add(selected_idx)
    for idx in sorted(winners_to_save):
        row = results[idx]
        fam = row["family"]
        m, p, cfg = family_models[fam]
        if cfg["key"] != row["key"]:
            raise AssertionError(f"Expected retained family winner for {row['key']}, got {cfg['key']}")
        destination = run_dir / "models" / f"{row['key']}.joblib"
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model": m, "pca": p, "candidate": row,
                   "feature_profile": "improved_v2",
                   "decision_protocol": "gallery_mean_v1", "aggregation_method": "mean",
                   "feature_configuration": {"descriptor": row["descriptor"],
                     "sample_dimension": (8100 if row["descriptor"] in ("hog", "hog_l2_normalized") else
                       8110 if row["descriptor"] == "combined" else int(row["descriptor"].split("_")[1]) + (10 if row["descriptor"].endswith("_lbp") else 0)),
                     "pair_dimension": row["pair_dimension"],
                     "pair_representation": "absolute difference + elementwise product + cosine",
                     "pca_training_identity_only": bool(p is not None),
                     "sample_l2_normalized": row["descriptor"] == "hog_l2_normalized"},
                   "threshold": row["validation"]["threshold"],
                   "threshold_cohort": "validation", "test_scored": False,
                   "threshold_policy": adaptive["threshold_policy"] if adaptive_selected else {
                       "type": "global_validation_hter", "threshold": threshold,
                       "quality_action": "RECAPTURE_REQUIRED on existing hard quality warnings"}}
        joblib.dump(payload, destination, compress=3)
        artifact_index[row["key"]] = {"path": str(destination.relative_to(ROOT)), "sha256": sha256(destination),
                                       "selected_globally": idx == selected_idx}
    transform_dir = run_dir / "pca_transforms"
    transform_dir.mkdir(parents=True, exist_ok=True)
    for component_count in (64, 128, 256, 512):
        transform_path = transform_dir / f"hog_pca_{component_count}.joblib"
        joblib.dump(truncate_pca(pca_max, component_count), transform_path, compress=3)
        artifact_index[f"hog_pca_transform_{component_count}"] = {
            "path": str(transform_path.relative_to(ROOT)), "sha256": sha256(transform_path),
            "fit_data": "training identities only", "explained_variance_ratio": pca_variance[str(component_count)]}

    # Now, after freeze, evaluate exactly one candidate once on the known historical test identities.
    test_specs = load_trial_specs(test_path)
    if len(test_specs) != 1848:
        raise ValueError(f"Unexpected final test trial count: {len(test_specs)}")
    test_started = time.perf_counter()
    existing_test_result = run_dir / "selected_test_result.json"
    existing_test_trials = run_dir / "test_selected_trials.csv"
    if resume_dir is not None and existing_test_result.is_file() and existing_test_trials.is_file():
        # A prior finalization attempt already scored and persisted the sealed test
        # cohort once. Load its frozen outputs instead of evaluating it again.
        test_summary = read_json(existing_test_result)
        scored_test = read_csv(existing_test_trials)
        saved_adaptive_rows = read_csv(run_dir / "adaptive_test_trials.csv")
        # A failed CSV re-export can leave only a header. The adaptive result file
        # was written alongside the original one-pass test scoring and retains
        # the same probe scores, labels, and gallery IDs.
        if not scored_test and saved_adaptive_rows:
            scored_test = [dict(row) for row in saved_adaptive_rows]
            for row in scored_test:
                row["threshold_used"] = ""
                row["quality_category"] = ""
                row["recapture_required"] = ""
        for row in scored_test:
            row["reference_sample_ids"] = json.loads(row["reference_sample_ids"])
            row["individual_reference_scores"] = json.loads(row["individual_reference_scores"])
            row["quality"] = parse_quality(row["quality"])
            row["label"] = int(row["label"])
            row["score"] = float(row["score"])
        adaptive_test_rows = saved_adaptive_rows
        for row in adaptive_test_rows:
            row["reference_sample_ids"] = json.loads(row["reference_sample_ids"])
            row["individual_reference_scores"] = json.loads(row["individual_reference_scores"])
            row["quality"] = parse_quality(row["quality"])
            row["label"] = int(row["label"]); row["score"] = float(row["score"])
            row["threshold_used"] = float(row["threshold_used"])
            row["recapture_required"] = row["recapture_required"].lower() == "true"
    else:
        scored_test = score_trials(model, test_specs, cache, id_to_idx, selected["descriptor"], pca_obj,
                                   selected_feature_cache)
        test_summary = metrics([x["label"] for x in scored_test], [x["score"] for x in scored_test], threshold)
        test_summary["frozen_threshold"] = threshold
        test_summary["historically_evaluated_test_cohort"] = True
        test_summary["interpretation"] = "continued benchmark evaluation; not a newly untouched independent confirmation"
        if conservative is not None:
            test_summary["conservative_validation_threshold"] = conservative[2]
            test_summary["at_conservative_validation_threshold"] = metrics(
                [x["label"] for x in scored_test], [x["score"] for x in scored_test], conservative[2])
        test_policy_thresholds = cat_threshold if adaptive_selected else {}
        adaptive_test_rows = []
        for row in scored_test:
            category = quality_category(row["quality"], adaptive["quality_boundaries"])
            row_threshold = test_policy_thresholds.get(category, threshold)
            recapture = minimum_quality_failure(row["quality"])
            adaptive_test_rows.append({**row, "threshold_used": row_threshold,
                                       "quality_category": category, "recapture_required": recapture})
        evaluable = [r for r in adaptive_test_rows if not r["recapture_required"]]
        if evaluable:
            adaptive_test_summary = metrics([x["label"] for x in evaluable],
                                             [x["score"] for x in evaluable], threshold)
            ay = np.asarray([x["label"] for x in evaluable], dtype=np.int8)
            ap = np.asarray([int(x["score"] >= x["threshold_used"]) for x in evaluable], dtype=np.int8)
            tn, fp, fn, tp = confusion_matrix(ay, ap, labels=[0, 1]).ravel()
            adaptive_test_summary["adaptive_decisions"] = {
                "accuracy": float(accuracy_score(ay, ap)), "far": float(fp / (fp + tn)) if fp + tn else 0.0,
                "frr": float(fn / (fn + tp)) if fn + tp else 0.0,
                "hter": float(((fp / (fp + tn)) if fp + tn else 0.0) + ((fn / (fn + tp)) if fn + tp else 0.0)) / 2,
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                "policy_applied": "validation adaptive categories" if adaptive_selected else "global fallback",
                "validation_selected_adaptive": adaptive_selected,
                "recapture_required_trials": len(adaptive_test_rows) - len(evaluable),
                "total_trials": len(adaptive_test_rows),
            }
        else:
            adaptive_test_summary = {"error": "all test trials require recapture", "total_trials": len(adaptive_test_rows)}
        test_summary["adaptive_policy_comparison"] = adaptive_test_summary
    test_summary["participant_cluster_bootstrap"] = group_bootstrap_ci(
        scored_test, threshold, seed=20261115, reps=500)
    save_trials(run_dir / "test_selected_trials.csv", scored_test, threshold)
    save_trials(run_dir / "validation_selected_trials.csv", scored_val, threshold)
    write_json(run_dir / "selected_test_result.json", test_summary)
    write_json(run_dir / "candidate_artifact_hashes.json", artifact_index)
    save_trials(run_dir / "adaptive_test_trials.csv", adaptive_test_rows, threshold)

    # ROC curve and threshold curves for selected model.
    curve = _curve([x["label"] for x in scored_test], [x["score"] for x in scored_test])
    with (run_dir / "selected_test_roc.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["far", "frr", "tpr", "threshold"])
        writer.writeheader()
        writer.writerows(curve["roc"])
    with (run_dir / "validation_far_frr.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(["threshold", "far", "frr", "hter"])
        for s in np.unique([x["score"] for x in scored_val]):
            far, frr, _ = _threshold_rates(np.asarray([x["label"] for x in scored_val]),
                                            np.asarray([x["score"] for x in scored_val]), float(s))
            writer.writerow([float(s), far, frr, (far + frr) / 2])
    with (run_dir / "selected_validation_roc.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["far", "frr", "tpr", "threshold"])
        writer.writeheader()
        writer.writerows(_curve([x["label"] for x in scored_val], [x["score"] for x in scored_val])["roc"])
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
        ytest = np.asarray([x["label"] for x in scored_test]); stest = np.asarray([x["score"] for x in scored_test])
        fpr, tpr, _ = roc_curve(ytest, stest)
        plt.figure(figsize=(7, 6)); plt.plot(fpr, tpr, label=f"{selected['key']} AUC={test_summary['auc']:.3f}")
        plt.plot([0, 1], [0, 1], "--", color="gray"); plt.xlabel("False accept rate"); plt.ylabel("True accept rate")
        plt.legend(); plt.tight_layout(); plt.savefig(run_dir / "selected_test_roc.png", dpi=150); plt.close()
        g = stest[ytest == 1]; i = stest[ytest == 0]
        plt.figure(figsize=(8, 5)); plt.hist(g, bins=30, alpha=.6, density=True, label="Genuine")
        plt.hist(i, bins=30, alpha=.6, density=True, label="Impostor"); plt.axvline(threshold, color="black", label="Frozen validation threshold")
        plt.legend(); plt.xlabel("Gallery mean score"); plt.tight_layout(); plt.savefig(run_dir / "selected_test_scores.png", dpi=150); plt.close()
        yval = np.asarray([x["label"] for x in scored_val]); sval = np.asarray([x["score"] for x in scored_val])
        plt.figure(figsize=(8, 5)); plt.hist(sval[yval == 1], bins=30, alpha=.6, density=True, label="Validation genuine")
        plt.hist(sval[yval == 0], bins=30, alpha=.6, density=True, label="Validation impostor")
        plt.axvline(threshold, color="black", label="Frozen validation threshold")
        plt.legend(); plt.xlabel("Gallery mean score"); plt.tight_layout(); plt.savefig(run_dir / "selected_validation_scores.png", dpi=150); plt.close()
        vfar, vtpr, vthresholds = roc_curve(yval, sval)
        plt.figure(figsize=(7, 6)); plt.plot(vfar, vtpr, label=f"Validation AUC={roc_auc_score(yval, sval):.3f}")
        plt.plot([0, 1], [0, 1], "--", color="gray"); plt.xlabel("False accept rate"); plt.ylabel("True accept rate")
        plt.legend(); plt.tight_layout(); plt.savefig(run_dir / "selected_validation_roc.png", dpi=150); plt.close()
        frr_values = []
        far_values = []
        for candidate_threshold in vthresholds[1:]:
            far_value, frr_value, _ = _threshold_rates(yval, sval, float(candidate_threshold))
            far_values.append(far_value); frr_values.append(frr_value)
        plt.figure(figsize=(8, 5)); plt.plot(vthresholds[1:], far_values, label="FAR")
        plt.plot(vthresholds[1:], frr_values, label="FRR"); plt.axvline(threshold, color="black", linestyle="--", label="Frozen threshold")
        plt.xlabel("Threshold"); plt.ylabel("Error rate"); plt.legend(); plt.tight_layout()
        plt.savefig(run_dir / "validation_far_frr.png", dpi=150); plt.close()
        rows_plot = sorted(results, key=lambda r: r["validation"]["hter"])
        plt.figure(figsize=(11, 7)); names = [r["key"] for r in rows_plot]
        plt.barh(names, [r["validation"]["hter"] for r in rows_plot], color="#4196a6")
        plt.xlabel("Validation HTER"); plt.tight_layout(); plt.savefig(run_dir / "validation_candidate_comparison.png", dpi=150); plt.close()
    except Exception as exc:
        write_json(run_dir / "plot_error.json", {"error": f"{type(exc).__name__}: {exc}"})

    # Compare selected test result to fixed historical baselines; do not use for selection.
    baseline_table = {}
    for key, result in prior.items():
        baseline_table[key] = {"accuracy": result["test"]["at_frozen_threshold"]["accuracy"],
                               "auc": result["test"]["auc"], "far": result["test"]["at_frozen_threshold"]["far"],
                               "frr": result["test"]["at_frozen_threshold"]["frr"],
                               "hter": result["test"]["at_frozen_threshold"]["hter"]}
    all_comparison_rows = []
    for result in results:
        all_comparison_rows.append({"candidate": result["key"], "kind": "new_validation_candidate",
            "descriptor": result["descriptor"], "C": result["C"], "gamma": result["gamma"],
            "validation_auc": result["validation"]["auc"], "validation_hter": result["validation"]["hter"],
            "validation_far": result["validation"]["far"], "validation_frr": result["validation"]["frr"],
            "validation_threshold": result["validation"]["threshold"],
            "test_accuracy": test_summary["accuracy"] if result["key"] == selected["key"] else "",
            "test_auc": test_summary["auc"] if result["key"] == selected["key"] else "",
            "test_far": test_summary["far"] if result["key"] == selected["key"] else "",
            "test_frr": test_summary["frr"] if result["key"] == selected["key"] else "",
            "test_hter": test_summary["hter"] if result["key"] == selected["key"] else "",
            "selected_validation": result["key"] == selected["key"]})
    for key, result in prior.items():
        all_comparison_rows.append({"candidate": key, "kind": "historical_fixed_baseline",
            "descriptor": result.get("feature"), "validation_auc": result.get("validation", {}).get("auc", ""),
            "validation_hter": result.get("validation", {}).get("balanced", {}).get("hter", ""),
            "validation_far": result.get("validation", {}).get("balanced", {}).get("far", ""),
            "validation_frr": result.get("validation", {}).get("balanced", {}).get("frr", ""),
            "validation_threshold": result.get("validation", {}).get("balanced_threshold", ""),
            "test_accuracy": result["test"]["at_frozen_threshold"]["accuracy"],
            "test_auc": result["test"]["auc"], "test_far": result["test"]["at_frozen_threshold"]["far"],
            "test_frr": result["test"]["at_frozen_threshold"]["frr"],
            "test_hter": result["test"]["at_frozen_threshold"]["hter"], "selected_validation": False})
    comparison_fields = sorted({key for row in all_comparison_rows for key in row})
    with (run_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=comparison_fields)
        writer.writeheader(); writer.writerows(all_comparison_rows)
    write_json(run_dir / "comparison.json", {"selected_by_validation": selected["key"],
        "selection_cohort": "validation only", "new_candidates": results,
        "historical_baselines": baseline_table, "selected_test": test_summary,
        "no_automatic_activation": True})
    production_after = {k: sha256(p) for k, p in PRODUCTION.items()}
    if production_after != inputs["production_hashes"]:
        raise RuntimeError(f"Production preservation hashes changed: before={inputs['production_hashes']} after={production_after}")
    metadata = {
        "run_id": run_id, "finalized_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_id": SOURCE_RUN.name, "feature_cache": str(CACHE_PATH.relative_to(ROOT)),
        "feature_cache_sha256": inputs["cache_hash"], "feature_cache_shape": [13233, 8110],
        "manifest_sha256": sha256(SOURCE_RUN / "sample_manifest.csv"),
        "split_identity_counts": {k: len(inputs["split"][k]) for k in ("train", "validation", "test")},
        "training_pair_rows": 2000, "training_pair_class_counts": {"genuine": 1000, "impostor": 1000},
        "validation_trials": len(validation), "test_trials": len(test_specs),
        "pca": {"training_images": len(train_indices), "seed": SEED_PCA,
                "solver": "randomized", "fit_seconds": pca_time,
                "fit_seconds_not_captured": pca_time is None,
                "explained_variance_ratio": pca_variance},
        "seeds": {"svm_random_state": SEED_MODELS, "pca": SEED_PCA},
        "memory": {"budget_bytes": RAM_BUDGET, "largest_pair_matrix_bytes": max(r["training_pair_matrix_bytes"] for r in results),
                   "pca_estimated_working_bytes": estimated_pca_bytes},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__},
        "production_hashes_before": inputs["production_hashes"],
        "production_hashes_after": production_after,
        "selected_candidate": selected["key"], "test_elapsed_seconds": time.perf_counter() - test_started,
        "finalization_elapsed_seconds": time.perf_counter() - start_all,
        "test_cohort_previously_evaluated": True,
        "production_activation": "not performed",
    }
    write_json(run_dir / "run_metadata.json", metadata)
    write_json(run_dir / "historical_baseline_comparison.json", baseline_table)
    write_json(run_dir / "production_preservation.json", {"before": inputs["production_hashes"],
                "after": production_after, "unchanged": inputs["production_hashes"] == production_after})
    print(f"RUN COMPLETE {run_id}; selected={selected['key']}; validation HTER={selected['validation']['hter']:.4f}; test AUC={test_summary['auc']:.4f}; finalization={metadata['finalization_elapsed_seconds']:.1f}s", flush=True)
    print(f"OUTPUT={run_dir}", flush=True)


if __name__ == "__main__":
    main()

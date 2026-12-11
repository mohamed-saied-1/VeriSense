from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
import tracemalloc
try:
    import psutil
except ImportError:
    psutil = None
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("MPLBACKEND", "Agg")

from app.config import DB_PATH, DATA_DIR
from app.features import DEFAULT_PROFILE, face_features
from app.lfw_research import (
    allocate_gallery_samples, balanced_training_pairs, discover_lfw_images,
    fit_quality_thresholds, group_bootstrap_ci, image_identity_counts,
    gallery_positive_scores, minimum_quality_failure, quality_category, score_summary, split_lfw_identities,
)
from app.model_registry import validate_face_artifact
from app.verification import _positive_scores, pair

DATASET_ROOT = ROOT / "datasets" / "face" / "LFW"
OUTPUT_ROOT = DATA_DIR / "experiments" / "lfw_classical_adaptive"
SEED = 20261108
SPLIT_SEED = 20261108
ALLOCATION_SEED = 20261109
PAIR_SEED = 20261110
# Conservative experiment defaults. LFW has a very large identity gallery; a
# full 2,500-pair RBF fit made validation scoring impractically expensive here.
IMPOSTOR_CLAIMS_PER_PROBE = 10
MAX_PAIRS_PER_CLASS = 1000
PAIR_FEATURES = {"hog": (8100, "face_hog_v2"), "lbp": (10, "face_lbp_v2"),
                 "combined": (8110, "improved_v2")}
PRODUCTION_ARTIFACT = DATA_DIR / "models" / "deployments" / "orl_face_combined_svm_run_20261107T160315856420Z.joblib"
ACTIVE_POINTER = DATA_DIR / "models" / "active_face_model.json"
EXPECTED_ORL_SHA256 = "fdc420cbd48f8d8881fd028947546b90c198547476c45d86acb7a055a9ab25a2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def dump_csv(path: Path, rows: list[dict], fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            out = {k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
                   for k, v in row.items()}
            w.writerow(out)


def descriptor(feature_row: np.ndarray, kind: str) -> np.ndarray:
    if kind == "hog":
        return np.asarray(feature_row[:8100], dtype=np.float32)
    if kind == "lbp":
        return np.asarray(feature_row[8100:8110], dtype=np.float32)
    return np.asarray(feature_row[:8110], dtype=np.float32)


def pair_row(features, a: int, b: int, kind: str):
    return pair(descriptor(features[a], kind), descriptor(features[b], kind))


def write_pair_matrix(features, pair_specs, kind, destination: Path):
    dim = PAIR_FEATURES[kind][0] * 2 + 1
    matrix = np.empty((len(pair_specs), dim), dtype=np.float32)
    labels = np.empty(len(pair_specs), dtype=np.int8)
    for row_idx, (a, b, label) in enumerate(pair_specs):
        matrix[row_idx] = pair_row(features, a, b, kind)
        labels[row_idx] = label
    return matrix, labels


def rss_bytes():
    if psutil is None:
        return None
    return int(psutil.Process().memory_info().rss)


def make_trial_specs(allocations, split_ids, cache_rows, seed):
    rng = random.Random(seed)
    claim_ids = sorted(allocations)
    specs = []
    for actual in sorted(split_ids):
        gallery = allocations[actual]["reference_indices"]
        for probe_index in allocations[actual]["probe_indices"]:
            probe = cache_rows[probe_index]
            specs.append({"actual_subject_id": actual, "claimed_identity_id": actual,
                          "probe_index": int(probe_index), "query_sample_id": probe["sample_id"],
                          "query_sha256": probe["sha256"], "reference_indices": list(gallery),
                          "reference_sample_ids": [cache_rows[i]["sample_id"] for i in gallery],
                          "label": 1, "quality": probe["quality"], "query_session_id": "lfw_dataset"})
            impostor_ids = [x for x in claim_ids if x != actual]
            rng.shuffle(impostor_ids)
            for claimed in impostor_ids[:min(IMPOSTOR_CLAIMS_PER_PROBE, len(impostor_ids))]:
                ref = allocations[claimed]["reference_indices"]
                specs.append({"actual_subject_id": actual, "claimed_identity_id": claimed,
                              "probe_index": int(probe_index), "query_sample_id": probe["sample_id"],
                              "query_sha256": probe["sha256"], "reference_indices": list(ref),
                              "reference_sample_ids": [cache_rows[i]["sample_id"] for i in ref],
                              "label": 0, "quality": probe["quality"], "query_session_id": "lfw_dataset"})
    return specs


def score_trials(model, features, specs, kind, chunk_comparisons=512):
    trial_rows = []
    compare_refs = []
    for trial_i, trial in enumerate(specs):
        for reference_position, ref_index in enumerate(trial["reference_indices"]):
            compare_refs.append((trial_i, reference_position, ref_index, trial["probe_index"]))
    out = np.empty(len(compare_refs), dtype=np.float64)
    for start in range(0, len(compare_refs), chunk_comparisons):
        chunk = compare_refs[start:start + chunk_comparisons]
        X = np.empty((len(chunk), PAIR_FEATURES[kind][0] * 2 + 1), dtype=np.float32)
        for j, (_, _, ref_index, probe_index) in enumerate(chunk):
            X[j] = pair_row(features, ref_index, probe_index, kind)
        out[start:start + len(chunk)] = gallery_positive_scores(model, X)
        del X
    by_trial = [[] for _ in specs]
    for comp, (trial_i, _, _, _) in zip(out, compare_refs):
        by_trial[trial_i].append(float(comp))
    for spec, ref_scores in zip(specs, by_trial):
        if len(ref_scores) != 3:
            raise ValueError("gallery_mean_v1 experiment requires exactly three references")
        trial_rows.append({
            "actual_subject_id": spec["actual_subject_id"],
            "claimed_identity_id": spec["claimed_identity_id"],
            "query_sample_id": spec["query_sample_id"], "query_sha256": spec["query_sha256"],
            "query_session_id": spec["query_session_id"],
            "reference_sample_ids": spec["reference_sample_ids"],
            "individual_reference_scores": ref_scores,
            "score": float(np.mean(ref_scores)), "label": int(spec["label"]),
            "quality": spec["quality"], "quality_scalar": spec.get("quality_scalar"),
            "predicted": None,
        })
    return trial_rows


def trial_metrics(trials, threshold):
    y = [r["label"] for r in trials]
    scores = [r["score"] for r in trials]
    actual = [r["actual_subject_id"] for r in trials]
    claimed = [r["claimed_identity_id"] for r in trials]
    summary = score_summary(y, scores, actual_subjects=actual, claimed_subjects=claimed)
    from app.lfw_research import binary_rates
    summary["at_frozen_threshold"] = binary_rates(y, scores, threshold)
    summary["confidence_intervals"] = group_bootstrap_ci(trials, threshold, seed=SEED)
    for row in trials:
        row["predicted"] = int(row["score"] >= threshold)
    return summary


def plot_report(run_dir, comparison, validation_by_model, selected):
    import matplotlib.pyplot as plt
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    for key, item in comparison.items():
        roc = item.get("test", {}).get("roc", [])
        if roc:
            ax.plot([p["far"] for p in roc], [1 - p["frr"] for p in roc],
                    label=f"{key} AUC={item['test']['auc']:.3f}")
    ax.plot([0, 1], [0, 1], color="#777", linestyle="--", linewidth=1)
    ax.set(xlabel="False Accept Rate", ylabel="True Accept Rate", title="LFW held-out ROC curves")
    ax.grid(alpha=.2); ax.legend(fontsize=7, loc="lower right"); fig.tight_layout()
    fig.savefig(plot_dir / "roc_comparison.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for key, vals in validation_by_model.items():
        ax.plot([x["threshold"] for x in vals], [x["far"] for x in vals], label=f"{key} FAR")
        ax.plot([x["threshold"] for x in vals], [x["frr"] for x in vals], linestyle="--", label=f"{key} FRR")
    ax.set(xlabel="Threshold", ylabel="Rate", title="Validation FAR / FRR versus threshold")
    ax.set_ylim(0, 1); ax.grid(alpha=.2); ax.legend(fontsize=6, ncol=2); fig.tight_layout()
    fig.savefig(plot_dir / "validation_far_frr.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    val = validation_by_model.get(selected, [])
    ax.plot([x["threshold"] for x in val], [x["far"] for x in val], label="FAR")
    ax.plot([x["threshold"] for x in val], [x["frr"] for x in val], label="FRR")
    ax.set(xlabel="Threshold", ylabel="Rate", title=f"Selected validation operating curve — {selected}")
    ax.set_ylim(0, 1); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(plot_dir / "selected_validation_far_frr.png", dpi=160); plt.close(fig)


def main():
    files = discover_lfw_images(DATASET_ROOT)
    run_id = "lfw_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "models").mkdir(); (run_dir / "plots").mkdir()
    db_hash_before = sha256(DB_PATH) if DB_PATH.exists() else None
    orl_validation = validate_face_artifact(PRODUCTION_ARTIFACT)
    orl_hash_before = orl_validation["sha256"]
    if orl_hash_before.lower() != EXPECTED_ORL_SHA256:
        raise RuntimeError(f"ORL production artifact hash mismatch; expected {EXPECTED_ORL_SHA256}, got {orl_hash_before}. No training started.")
    active_hash_before = sha256(ACTIVE_POINTER)
    identity_counts = image_identity_counts(files)
    atomic_json(run_dir / "dataset_discovery.json", {"root": str(DATASET_ROOT.resolve()), **identity_counts})
    print(f"run={run_id} images={len(files)} identities={identity_counts['identity_count']}", flush=True)

    cache_path = run_dir / "feature_cache.npy"
    cache = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32,
                                      shape=(len(files), 8110))
    cache[:] = 0
    duplicate_groups = defaultdict(list)
    manifest = []
    cache_rows = [None] * len(files)
    import cv2
    start_time = time.time()
    observed_rss = {"extraction_start": rss_bytes()}
    for index, source in enumerate(files):
        row = {"sample_id": f"lfw_{index:06d}", "identity_id": source["identity"],
               "relative_path": source["relative_path"], "source_sha256": None,
               "extraction_status": "pending", "failure_reason": "", "feature_dimension": 0,
               "usable": False, "quality": {}}
        try:
            raw = source["path"].read_bytes()
            row["source_sha256"] = hashlib.sha256(raw).hexdigest()
            duplicate_groups[row["source_sha256"]].append(index)
            decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            if decoded is not None:
                row["source_width"], row["source_height"] = map(int, (decoded.shape[1], decoded.shape[0]))
            vector, quality = face_features(raw)
            row["quality"] = quality
            row["feature_dimension"] = int(vector.size)
            if vector.size != 8110 or not np.isfinite(vector).all():
                raise ValueError("Extractor returned incompatible or non-finite feature vector.")
            cache[index] = vector
            if int(quality.get("faces_detected", 0)) != 1:
                row["extraction_status"] = "excluded_ambiguous_multiple_detection"
                row["failure_reason"] = f"Haar returned {quality.get('faces_detected')} boxes; selected largest crop is ambiguous for LFW."
            else:
                row["extraction_status"] = "success"
                row["usable"] = True
                cache_rows[index] = {"sample_id": row["sample_id"], "identity_id": row["identity_id"],
                                     "relative_path": row["relative_path"], "sha256": row["source_sha256"],
                                     "quality": quality}
        except Exception as exc:
            row["extraction_status"] = "failed"
            row["failure_reason"] = f"{type(exc).__name__}: {exc}"
        manifest.append(row)
        if (index + 1) % 200 == 0 or index + 1 == len(files):
            cache.flush()
            dump_csv(run_dir / "sample_manifest.csv", manifest)
            print(f"extracted={index+1}/{len(files)} elapsed={time.time()-start_time:.1f}s", flush=True)
            observed_rss["extraction_peak_sampled"] = max(x for x in (observed_rss.get("extraction_peak_sampled"), rss_bytes()) if x is not None) if rss_bytes() is not None else observed_rss.get("extraction_peak_sampled")

    duplicate_files = 0
    duplicate_groups_list = []
    for digest, indices in duplicate_groups.items():
        if len(indices) > 1:
            duplicate_files += len(indices)
            duplicate_groups_list.append({"sha256": digest, "sample_ids": [manifest[i]["sample_id"] for i in indices],
                                          "identities": sorted({manifest[i]["identity_id"] for i in indices})})
            for i in indices:
                manifest[i]["usable"] = False
                manifest[i]["extraction_status"] = "excluded_exact_duplicate"
                manifest[i]["failure_reason"] = f"Duplicate SHA-256 content group ({len(indices)} copies)."
                cache_rows[i] = None
    for row in manifest:
        row["partition"] = "excluded"
    successful = [r for r in manifest if r["usable"]]
    by_identity = defaultdict(list)
    for i, r in enumerate(manifest):
        if r["usable"] and cache_rows[i] is not None:
            by_identity[r["identity_id"]].append(i)
    for ids in by_identity.values():
        ids.sort(key=lambda i: manifest[i]["relative_path"])
    split = split_lfw_identities(by_identity, SPLIT_SEED)
    for group in ("train", "validation", "test"):
        for identity in split[group]:
            for i in by_identity[identity]:
                manifest[i]["partition"] = group
    dump_csv(run_dir / "sample_manifest.csv", manifest)
    atomic_json(run_dir / "exact_duplicate_groups.json", duplicate_groups_list)
    atomic_json(run_dir / "identity_split.json", split)
    split_counts = {g: {"identities": len(split[g]), "samples": sum(len(by_identity[x]) for x in split[g])}
                     for g in ("train", "validation", "test")}
    atomic_json(run_dir / "run_metadata.json", {
        "run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(DATASET_ROOT.resolve()), "dataset_format": "nested identity folders",
        "profile": DEFAULT_PROFILE, "descriptor_dimensions": {"hog":8100,"lbp":10,"combined":8110},
        "pair_dimensions": {"hog":16201,"lbp":21,"combined":16221},
        "seeds": {"split": SPLIT_SEED, "allocation": ALLOCATION_SEED,"pairs":PAIR_SEED,"models":42},
        "identity_split_counts": split_counts, "exploratory": split["exploratory"],
        "production_activation_prohibited": split["activation_prohibited"],
        "extraction_counts": {"source_files":len(files),"successful_unambiguous":len(successful),
           "failed":sum(r["extraction_status"]=="failed" for r in manifest),
           "ambiguous_multi_detection":sum(r["extraction_status"]=="excluded_ambiguous_multiple_detection" for r in manifest),
           "duplicate_excluded_files":duplicate_files},
        "software": {"python":platform.python_version(),"numpy":np.__version__,"scikit_learn":sklearn.__version__,"opencv":cv2.__version__},
        "training_limits": {"pairs_per_class_cap":MAX_PAIRS_PER_CLASS,"cpu_workers":2,"ram_budget_bytes":6*1024**3,
           "max_combined_training_matrix_bytes":MAX_PAIRS_PER_CLASS*2*16221*4,
           "max_combined_training_matrix_mib":round(MAX_PAIRS_PER_CLASS*2*16221*4/1024**2,2)},
        "production_before": {"orl_artifact_sha256":orl_hash_before,"active_pointer_sha256":active_hash_before,"database_sha256":db_hash_before},
    })
    cache.flush()
    del cache
    gc.collect()
    observed_rss["after_extraction_release"] = rss_bytes()

    allocation = {"validation": allocate_gallery_samples(by_identity, split["validation"], ALLOCATION_SEED),
                  "test": allocate_gallery_samples(by_identity, split["test"], ALLOCATION_SEED + 1)}
    atomic_json(run_dir / "gallery_allocation.json", allocation)
    pairs, pair_stats = balanced_training_pairs({k:v for k,v in by_identity.items() if k in set(split["train"])},
                                                 MAX_PAIRS_PER_CLASS, PAIR_SEED)
    if not any(x[2] for x in pairs) or not any(not x[2] for x in pairs):
        raise RuntimeError(f"Training pairs unavailable or unbalanced: {pair_stats}")
    dump_csv(run_dir / "training_pair_manifest.csv", [
        {"sample_a":manifest[a]["sample_id"],"identity_a":manifest[a]["identity_id"],
         "sample_b":manifest[b]["sample_id"],"identity_b":manifest[b]["identity_id"],"label":label}
        for a,b,label in pairs])
    atomic_json(run_dir / "training_pair_counts.json", pair_stats)

    val_specs = make_trial_specs(allocation["validation"], split["validation"], cache_rows, ALLOCATION_SEED + 10)
    test_specs = make_trial_specs(allocation["test"], split["test"], cache_rows, ALLOCATION_SEED + 11)
    for specs in (val_specs, test_specs):
        for spec in specs:
            spec["quality_scalar"] = float(__import__("app.lfw_research", fromlist=["quality_scalar"]).quality_scalar(spec["quality"]))
    np_cache = np.load(cache_path, mmap_mode="r")
    validation_results, validation_by_model = {}, {}
    total_pair_bytes = 0
    observed_rss["before_training"] = rss_bytes()
    experiments = [(feat, alg) for feat in ("hog","lbp","combined") for alg in ("svm","random_forest")]
    for feat, algorithm in experiments:
        key = f"{feat}_{algorithm}"
        print(f"training={key}", flush=True)
        try:
            x_path = run_dir / f".training_{key}.npy"
            X, y = write_pair_matrix(np_cache, pairs, feat, x_path)
            total_pair_bytes = max(total_pair_bytes, int(X.nbytes))
            observed_rss[f"{key}_before_fit"] = rss_bytes()
            if algorithm == "svm":
                model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale",
                    class_weight="balanced", probability=False, random_state=42))
                parameters = {"C":1.0,"kernel":"rbf","gamma":"scale","class_weight":"balanced","probability":False,"random_state":42}
            else:
                model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200,
                    class_weight="balanced", random_state=42, n_jobs=2))
                parameters = {"n_estimators":200,"class_weight":"balanced","random_state":42,"n_jobs":2}
            model.fit(X,y)
            observed_rss[f"{key}_after_fit"] = rss_bytes()
            del X,y
            gc.collect()
            val_trials = score_trials(model, np_cache, val_specs, feat)
            yv = [r["label"] for r in val_trials]; sv = [r["score"] for r in val_trials]
            from app.verification import _select_threshold, _threshold_rates
            threshold, far, frr, candidate_count = _select_threshold(np.asarray(yv), np.asarray(sv))
            summary = score_summary(yv, sv,
                actual_subjects=[r["actual_subject_id"] for r in val_trials],
                claimed_subjects=[r["claimed_identity_id"] for r in val_trials])
            summary["threshold"] = float(threshold)
            summary["balanced_threshold_rates"] = {"far":float(far),"frr":float(frr),"hter":float((far+frr)/2)}
            summary["candidate_threshold_count"] = int(candidate_count)
            impostors = np.asarray(sv)[np.asarray(yv)==0]
            actual_impostors = len({r["actual_subject_id"] for r in val_trials if r["label"]==0})
            claimed_impostors = len({r["claimed_identity_id"] for r in val_trials if r["label"]==0})
            summary["conservative_far_target_supported"] = bool(len(impostors)>=300 and actual_impostors>=30 and claimed_impostors>=30)
            summary["conservative_support_basis"] = {"impostor_trials":len(impostors),"actual_subjects":actual_impostors,"claimed_identities":claimed_impostors}
            quality_policy = fit_quality_thresholds(val_trials,float(threshold))
            policy={"policy_id":"lfw_quality_adaptive_v1","global_balanced_threshold":float(threshold),
                    "global_conservative_threshold":summary["conservative_threshold"],
                    "conservative_target_far":.01,"conservative_target_supported":summary["conservative_far_target_supported"],
                    **quality_policy,
                    "minimum_quality_rule":{"recapture_required":True,"warning_codes":["blur","brightness","contrast","crop_area"]},
                    "fallback":"use global balanced threshold; never lower threshold for POOR; hard quality warning => RECAPTURE_REQUIRED"}
            validation_results[key]={"feature":feat,"algorithm":algorithm,"validation":summary,
                                     "threshold_policy":policy,"validation_trials":len(val_trials),
                                     "genuine_trials":int(sum(yv)),"impostor_trials":int(len(yv)-sum(yv)),
                                     "parameters":parameters}
            validation_by_model[key]=[{"threshold":float(t),"far":_threshold_rates(np.asarray(yv),np.asarray(sv),float(t))[0],
                                       "frr":_threshold_rates(np.asarray(yv),np.asarray(sv),float(t))[1]}
                                      for t in np.unique(np.concatenate([np.asarray(sv),[threshold]]))]
            dump_csv(run_dir / f"validation_trials_{key}.csv",val_trials)
            metadata={"run_id":run_id,"candidate_key":key,"feature_profile":PAIR_FEATURES[feat][1],
               "feature_configuration":{"descriptor":feat,"sample_dimension":PAIR_FEATURES[feat][0],
                  "pair_dimension":PAIR_FEATURES[feat][0]*2+1,"pair_representation":"absolute difference + elementwise product + cosine"},
               "algorithm":algorithm,"algorithm_parameters":parameters,"threshold_policy":policy,
               "result":{"algorithm":algorithm,"feature_profile":PAIR_FEATURES[feat][1],"decision_protocol":"gallery_mean_v1",
                   "aggregation_method":"mean","feature_configuration":{"descriptor":feat,"sample_dimension":PAIR_FEATURES[feat][0],"pair_dimension":PAIR_FEATURES[feat][0]*2+1},
                   "sample_feature_dimension":PAIR_FEATURES[feat][0],"pair_feature_dimension":PAIR_FEATURES[feat][0]*2+1,
                   "validation":{"threshold":float(threshold),"calibration_valid":bool(summary['unique_score_count']>1 and summary['auc']>.5),
                     "auc":summary['auc'],"far_at_threshold":far,"frr_at_threshold":frr,"hter_at_threshold":(far+frr)/2,
                     "threshold_candidate_count":candidate_count},"test_scored":False,
                   "participants":{"train":split['train'],"validation":split['validation'],"test":split['test']}}}
            artifact={"model":model,"feature_profile":PAIR_FEATURES[feat][1],"decision_protocol":"gallery_mean_v1",
                      "aggregation_method":"mean","threshold":float(threshold),"threshold_policy":policy,
                      "feature_configuration":metadata["feature_configuration"],"result":metadata["result"],
                      "artifact_metadata":metadata}
            joblib.dump(artifact,run_dir/f"models/{key}.joblib",compress=3)
            atomic_json(run_dir/f"validation_{key}.json",validation_results[key])
            print(f"validated={key} auc={summary['auc']:.4f} hter={summary['balanced']['hter']:.4f}",flush=True)
        except Exception as exc:
            validation_results[key]={"feature":feat,"algorithm":algorithm,"error":f"{type(exc).__name__}: {exc}"}
            atomic_json(run_dir/f"failure_{key}.json",validation_results[key])
            print(f"FAILED {key}: {type(exc).__name__}: {exc}",flush=True)
        finally:
            if "x_path" in locals(): x_path.unlink(missing_ok=True)
            gc.collect()

    valid_keys=[k for k in validation_results if "error" not in validation_results[k]]
    if not valid_keys:
        raise RuntimeError("All six candidate models failed; see per-model failure JSON files.")
    selected=min(valid_keys,key=lambda k:(validation_results[k]["validation"]["balanced"]["hter"],
         validation_results[k]["validation"]["balanced"]["far"],k))
    frozen={k:validation_results[k]["validation"]["threshold"] for k in valid_keys}
    atomic_json(run_dir/"thresholds_frozen_before_test.json",{"selected_by":"minimum validation HTER, then FAR, then candidate key",
        "selected_candidate":selected,"thresholds":frozen,"test_scoring_started_after_utc":datetime.now(timezone.utc).isoformat()})

    comparison={}
    selected_test_trials=None
    for key in valid_keys:
        feat=validation_results[key]["feature"]
        try:
            artifact_path=run_dir/f"models/{key}.joblib"
            artifact=joblib.load(artifact_path)
            model=artifact["model"]
            test_trials=score_trials(model,np_cache,test_specs,feat)
            fixed=frozen[key]
            test_summary=trial_metrics(test_trials,fixed)
            if key==selected:
                selected_test_trials=test_trials
            dump_csv(run_dir/f"test_trials_{key}.csv",test_trials)
            comparison[key]={"feature":feat,"algorithm":validation_results[key]["algorithm"],
                "validation":validation_results[key]["validation"],"threshold":fixed,"test":test_summary}
            atomic_json(run_dir/f"test_{key}.json",test_summary)
            roc_rows=[{"threshold":p["threshold"],"far":p["far"],"frr":p["frr"],"tpr":p["tpr"]}
                      for p in test_summary["roc"]]
            dump_csv(run_dir/f"roc_{key}.csv",roc_rows)
            artifact["result"]["test_scored"]=True
            fixed_metrics=test_summary["at_frozen_threshold"]
            artifact["result"]["test_metrics"]={"accuracy":fixed_metrics["accuracy"],"auc":test_summary["auc"],
                "far":fixed_metrics["far"],"frr":fixed_metrics["frr"],"eer":test_summary["eer"],
                "eer_threshold":test_summary["eer_threshold"],"confusion_matrix":fixed_metrics["confusion_matrix"],
                "genuine_trials":fixed_metrics["genuine_trials"],"impostor_trials":fixed_metrics["impostor_trials"]}
            artifact["artifact_metadata"]["result"]=artifact["result"]
            joblib.dump(artifact,artifact_path,compress=3)
        except Exception as exc:
            comparison[key]={"error":f"{type(exc).__name__}: {exc}"}
            print(f"TEST FAILED {key}: {type(exc).__name__}: {exc}",flush=True)
        finally:
            gc.collect()
            observed_rss[f"{key}_after_test_release"] = rss_bytes()

    # Evaluate the untouched ORL model at its stored threshold on the same held-out LFW galleries.
    try:
        orl_artifact=orl_validation["artifact"]
        orl_trials=score_trials(orl_artifact["model"],np_cache,test_specs,"combined")
        from app.lfw_research import binary_rates
        baseline_threshold=float(orl_validation["threshold"])
        baseline=trial_metrics(orl_trials,baseline_threshold)
        comparison["orl_baseline"]={"threshold":baseline_threshold,"model_id":"orl_face_combined_svm_run_20261107T160315856420Z",
                                     "test":baseline,"threshold_is_original":True}
        dump_csv(run_dir/"test_trials_orl_baseline.csv",orl_trials)
    except Exception as exc:
        comparison["orl_baseline"]={"error":f"{type(exc).__name__}: {exc}"}

    # Save adaptive-category test results for the validation-selected candidate only.
    if selected_test_trials is not None:
        val_policy=validation_results[selected]["threshold_policy"]
        adaptive_thresholds={k:v["threshold"] for k,v in val_policy["categories"].items()}
        selected_trials=selected_test_trials
        adaptive_labels=[]; adaptive_scores=[]
        for t in selected_trials:
            cat=quality_category(t["quality"],val_policy["quality_boundaries"])
            hard=minimum_quality_failure(t["quality"])
            t["quality_category"]=cat
            t["threshold_used_adaptive"]=(None if hard else adaptive_thresholds.get(cat,frozen[selected]))
            t["adaptive_decision"]=("RECAPTURE_REQUIRED" if hard else
                "ACCEPTED" if t["score"]>=t["threshold_used_adaptive"] else "REJECTED")
            if not hard:
                adaptive_labels.append(t["label"]);adaptive_scores.append(t["score"])
        adaptive_metrics=score_summary(adaptive_labels,adaptive_scores,
            actual_subjects=[r["actual_subject_id"] for r in selected_trials if not minimum_quality_failure(r["quality"])],
            claimed_subjects=[r["claimed_identity_id"] for r in selected_trials if not minimum_quality_failure(r["quality"])])
        adaptive_metrics["category_thresholds_frozen_from_validation"]=adaptive_thresholds
        dump_csv(run_dir/f"test_trials_{selected}.csv",selected_trials)
        comparison[selected]["test_adaptive_policy"]=adaptive_metrics
        val_by_category={}
        val_records=list(csv.DictReader((run_dir/f"validation_trials_{selected}.csv").open(encoding="utf-8")))
        for cat,info in val_policy["categories"].items():
            val_by_category[cat]=info
        atomic_json(run_dir/"adaptive_threshold_policy.json",val_policy)

    # Add exact participant-level trial counts and visual analysis files.
    validation_curves={k:[{"threshold":row["threshold"],"far":row["far"],"frr":row["frr"]} for row in v]
                       for k,v in validation_by_model.items()}
    atomic_json(run_dir/"validation_far_frr_curves.json",validation_curves)
    atomic_json(run_dir/"comparison.json",{"selected_candidate":selected,"selection_cohort":"validation only",
        "exploratory":split["exploratory"],"activation_prohibited":split["activation_prohibited"],"results":comparison})
    dump_csv(run_dir/"comparison.csv",[{"candidate":k,"feature":v.get("feature"),"algorithm":v.get("algorithm"),
        "validation_hter":v.get("validation",{}).get("balanced",{}).get("hter"),"threshold":v.get("threshold"),
        "test_accuracy":v.get("test",{}).get("at_frozen_threshold",{}).get("accuracy"),
        "test_auc":v.get("test",{}).get("auc"),"test_far":v.get("test",{}).get("at_frozen_threshold",{}).get("far"),
        "test_frr":v.get("test",{}).get("at_frozen_threshold",{}).get("frr"),"test_eer":v.get("test",{}).get("eer"),
        "error":v.get("error")} for k,v in comparison.items()])
    plot_report(run_dir,comparison,validation_by_model,selected)
    atomic_json(run_dir/"memory_report.json",{
        "pair_matrix_max_bytes":int(total_pair_bytes),"pair_matrix_max_mib":round(total_pair_bytes/1024**2,2),
        "cache_bytes":int(cache_path.stat().st_size),"major_array_budget_bytes":6*1024**3,
        "observed_rss_bytes":observed_rss,
        "notes":"One descriptor pair matrix was materialized at a time. Evaluation comparisons were batched in 512 reference-pair chunks; impostor feature matrices were not enumerated."})
    db_hash_after=sha256(DB_PATH) if DB_PATH.exists() else None
    orl_hash_after=sha256(PRODUCTION_ARTIFACT)
    active_hash_after=sha256(ACTIVE_POINTER)
    preservation={"database_before":db_hash_before,"database_after":db_hash_after,
        "database_unchanged_by_run":db_hash_before==db_hash_after,
        "orl_artifact_before":orl_hash_before,"orl_artifact_after":orl_hash_after,
        "orl_artifact_unchanged":orl_hash_before==orl_hash_after,
        "active_pointer_before":active_hash_before,"active_pointer_after":active_hash_after,
        "active_pointer_unchanged":active_hash_before==active_hash_after}
    atomic_json(run_dir/"production_preservation.json",preservation)
    final={"run_id":run_id,"run_dir":str(run_dir),"selected_candidate":selected,
        "split_counts":split_counts,"training_pairs":pair_stats,"models_succeeded":valid_keys,
        "models_failed":{k:v["error"] for k,v in validation_results.items() if "error" in v},
        "exploratory":split["exploratory"],"activation_prohibited":split["activation_prohibited"],
        "preservation":preservation,"peak_pair_matrix_mib":round(total_pair_bytes/1024**2,2)}
    atomic_json(run_dir/"final_summary.json",final)
    print(json.dumps(final,indent=2),flush=True)


if __name__ == "__main__":
    main()

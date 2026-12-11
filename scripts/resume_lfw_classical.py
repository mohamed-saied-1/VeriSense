"""Resume LFW experiments from a completed, disk-backed extraction run.

This second runner avoids repeating the expensive Haar/HOG/LBP extraction pass.
It uses the saved source manifest/cache and records a lower, measured-compute pair
cap and impostor-claim count in a new immutable run directory.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import scripts.run_lfw_classical as base
from app.config import DB_PATH, DATA_DIR
from app.lfw_research import (
    balanced_training_pairs, binary_rates, fit_quality_thresholds,
    group_bootstrap_ci, minimum_quality_failure, quality_category,
    score_summary, split_lfw_identities,
)
from app.model_registry import validate_face_artifact
from app.verification import _positive_scores, _select_threshold, _threshold_rates

PAIR_CAP = 1000
IMPOSTOR_CLAIMS = 10
SEED = 20261112
EXPECTED_ORL_SHA256 = base.EXPECTED_ORL_SHA256


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_source(source_run: Path):
    cache_path = source_run / "feature_cache.npy"
    manifest_path = source_run / "sample_manifest.csv"
    split_path = source_run / "identity_split.json"
    if not all(p.is_file() for p in (cache_path, manifest_path, split_path)):
        raise FileNotFoundError("Completed source feature cache, manifest, or identity split is missing.")
    manifest = []
    cache_rows = []
    by_identity = defaultdict(list)
    with manifest_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            row["quality"] = json.loads(row["quality"] or "{}")
            row["usable"] = str(row["usable"]).lower() == "true"
            manifest.append(row)
            if row["usable"]:
                index = len(manifest) - 1
                by_identity[row["identity_id"]].append(index)
                cache_rows.append({
                    "sample_id": row["sample_id"], "identity_id": row["identity_id"],
                    "relative_path": row["relative_path"], "sha256": row["source_sha256"],
                    "quality": row["quality"],
                })
            else:
                cache_rows.append(None)
    features = np.load(cache_path, mmap_mode="r")
    if features.shape != (len(manifest), 8110):
        raise ValueError(f"Source cache has incompatible shape {features.shape}.")
    split = json_load(split_path)
    # Recompute the split from retained vectors and assert the source manifest is consistent.
    expected = split_lfw_identities(by_identity, int(split["seed"]))
    if expected["train"] != split["train"] or expected["validation"] != split["validation"] or expected["test"] != split["test"]:
        raise ValueError("Saved identity split does not match the cached successful sample manifest.")
    return manifest, cache_rows, by_identity, split, features, cache_path


def write_artifact(model, key, feat, algorithm, params, threshold, policy, validation,
                   split, run_id, training_pair_counts, dimensions):
    profile = base.PAIR_FEATURES[feat][1]
    config = {"descriptor": feat, "sample_dimension": dimensions,
              "pair_dimension": dimensions * 2 + 1,
              "pair_representation": "absolute difference + elementwise product + cosine"}
    result = {
        "algorithm": algorithm, "feature_profile": profile,
        "decision_protocol": "gallery_mean_v1", "aggregation_method": "mean",
        "feature_configuration": config, "sample_feature_dimension": dimensions,
        "pair_feature_dimension": dimensions * 2 + 1,
        "validation": {"threshold": float(threshold),
                       "calibration_valid": bool(validation["unique_score_count"] > 1 and validation["auc"] > .5),
                       "auc": validation["auc"], "far_at_threshold": validation["balanced"]["far"],
                       "frr_at_threshold": validation["balanced"]["frr"],
                       "hter_at_threshold": validation["balanced"]["hter"],
                       "threshold_candidate_count": validation["candidate_threshold_count"]},
        "test_scored": False,
        "participants": {"train": split["train"], "validation": split["validation"], "test": split["test"]},
        "training_pair_counts": training_pair_counts,
    }
    metadata = {"run_id": run_id, "candidate_key": key, "feature_profile": profile,
                "feature_configuration": config, "algorithm": algorithm,
                "algorithm_parameters": params, "threshold_policy": policy,
                "result": result}
    return {"model": model, "feature_profile": profile, "decision_protocol": "gallery_mean_v1",
            "aggregation_method": "mean", "threshold": float(threshold),
            "threshold_policy": policy, "feature_configuration": config,
            "result": result, "artifact_metadata": metadata}


def main():
    args = sys.argv[1:]
    if len(args) != 1:
        raise SystemExit("Usage: python scripts/resume_lfw_classical.py <source-run-id>")
    source_run_id = args[0]
    source_run = base.OUTPUT_ROOT / source_run_id
    manifest, cache_rows, by_identity, split, features, cache_path = load_source(source_run)
    run_id = "lfw_resume_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = base.OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "models").mkdir(); (run_dir / "plots").mkdir()

    db_hash_before = sha256(DB_PATH) if DB_PATH.exists() else None
    active_hash_before = sha256(base.ACTIVE_POINTER)
    orl = validate_face_artifact(base.PRODUCTION_ARTIFACT)
    if orl["sha256"].lower() != EXPECTED_ORL_SHA256:
        raise RuntimeError("ORL deployment artifact hash changed; refusing to continue.")
    orl_hash_before = orl["sha256"]

    atomic = base.atomic_json
    atomic(run_dir / "source_cache.json", {"source_run_id": source_run_id,
        "source_feature_cache": str(cache_path.relative_to(ROOT)),
        "source_manifest_sha256": sha256(source_run / "sample_manifest.csv"),
        "reuse_read_only": True})
    shutil.copyfile(source_run / "sample_manifest.csv", run_dir / "sample_manifest.csv")
    shutil.copyfile(source_run / "identity_split.json", run_dir / "identity_split.json")
    atomic(run_dir / "gallery_allocation.json", {
        "validation": base.allocate_gallery_samples(by_identity, split["validation"], base.ALLOCATION_SEED),
        "test": base.allocate_gallery_samples(by_identity, split["test"], base.ALLOCATION_SEED + 1),
    })
    allocation = json_load(run_dir / "gallery_allocation.json")
    train_map = {i: by_identity[i] for i in split["train"]}
    pairs, pair_stats = balanced_training_pairs(train_map, PAIR_CAP, SEED)
    if pair_stats["genuine_used"] != pair_stats["impostor_used"] or not pair_stats["genuine_used"]:
        raise RuntimeError(f"Balanced training pair construction failed: {pair_stats}")
    base.dump_csv(run_dir / "training_pair_manifest.csv", [
        {"sample_a": manifest[a]["sample_id"], "identity_a": manifest[a]["identity_id"],
         "sample_b": manifest[b]["sample_id"], "identity_b": manifest[b]["identity_id"], "label": y}
        for a, b, y in pairs])
    atomic(run_dir / "training_pair_counts.json", pair_stats)

    # Build only the declared ten impostor claims per genuine probe.
    original = base.IMPOSTOR_CLAIMS_PER_PROBE
    base.IMPOSTOR_CLAIMS_PER_PROBE = IMPOSTOR_CLAIMS
    val_specs = base.make_trial_specs(allocation["validation"], split["validation"], cache_rows, SEED + 1)
    test_specs = base.make_trial_specs(allocation["test"], split["test"], cache_rows, SEED + 2)
    base.IMPOSTOR_CLAIMS_PER_PROBE = original
    for specs in (val_specs, test_specs):
        for spec in specs:
            spec["quality_scalar"] = float(__import__("app.lfw_research", fromlist=["quality_scalar"]).quality_scalar(spec["quality"]))
    base.atomic_json(run_dir / "gallery_protocol_counts.json", {
        "validation": {"genuine": sum(x["label"] for x in val_specs), "impostor": sum(not x["label"] for x in val_specs), "trials": len(val_specs)},
        "test": {"genuine": sum(x["label"] for x in test_specs), "impostor": sum(not x["label"] for x in test_specs), "trials": len(test_specs)},
        "references_per_gallery": 3, "impostor_claims_per_genuine_probe": IMPOSTOR_CLAIMS,
        "reference_probe_overlap": 0,
    })

    run_metadata = {
        "run_id": run_id, "source_run_id": source_run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(), "dataset_root": str(base.DATASET_ROOT.resolve()),
        "profile": "improved_v2", "descriptor_dimensions": {"hog":8100,"lbp":10,"combined":8110},
        "pair_dimensions": {"hog":16201,"lbp":21,"combined":16221},
        "seeds": {"split": split["seed"], "allocation": base.ALLOCATION_SEED, "training_pairs": SEED,
                  "claim_sampling": SEED + 1, "models":42},
        "identity_split_counts": {g:{"identities":len(split[g]),"samples":sum(len(by_identity[x]) for x in split[g])} for g in ("train","validation","test")},
        "exploratory": split["exploratory"], "production_activation_prohibited": split["activation_prohibited"],
        "training_limits": {"balanced_pairs_per_class":PAIR_CAP,"impostor_claims_per_genuine_probe":IMPOSTOR_CLAIMS,
            "pair_matrix_max_bytes":PAIR_CAP*2*16221*4,"ram_budget_bytes":6*1024**3,"cpu_workers":2},
        "source_extraction_counts": json_load(source_run / "run_metadata.json")["extraction_counts"],
        "software": {"python":platform.python_version(),"numpy":np.__version__,"scikit_learn":sklearn.__version__},
        "production_before": {"database_sha256":db_hash_before,"orl_artifact_sha256":orl_hash_before,
                              "active_pointer_sha256":active_hash_before},
        "threshold_selection": "validation gallery scores only: minimum HTER, then FAR, then candidate key",
    }
    atomic(run_dir / "run_metadata.json", run_metadata)

    validation_results, validation_curves = {}, {}
    experiments = [(feat, alg) for feat in ("hog","lbp","combined") for alg in ("svm","random_forest")]
    for feat, algorithm in experiments:
        key = f"{feat}_{algorithm}"
        print(f"training={key}", flush=True)
        try:
            X, y = base.write_pair_matrix(features, pairs, feat, run_dir / f".train_{key}.npy")
            if X.nbytes > 6 * 1024**3:
                raise MemoryError(f"Pair matrix exceeds 6 GiB: {X.nbytes} bytes")
            if algorithm == "svm":
                model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale",
                    class_weight="balanced", probability=False, random_state=42))
                params = {"kernel":"rbf","C":1.0,"gamma":"scale","class_weight":"balanced","probability":False,"random_state":42}
            else:
                model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200,
                    class_weight="balanced", random_state=42, n_jobs=2))
                params = {"n_estimators":200,"class_weight":"balanced","random_state":42,"n_jobs":2}
            model.fit(X, y)
            del X, y
            gc.collect()
            val_trials = base.score_trials(model, features, val_specs, feat)
            vy, vs = [r["label"] for r in val_trials], [r["score"] for r in val_trials]
            threshold, far, frr, candidate_count = _select_threshold(np.asarray(vy), np.asarray(vs))
            summary = score_summary(vy, vs, actual_subjects=[r["actual_subject_id"] for r in val_trials],
                                    claimed_subjects=[r["claimed_identity_id"] for r in val_trials])
            summary["threshold"] = float(threshold)
            summary["balanced_threshold_rates"] = {"far":float(far),"frr":float(frr),"hter":float((far+frr)/2)}
            summary["candidate_threshold_count"] = int(candidate_count)
            quality_policy = fit_quality_thresholds(val_trials, float(threshold))
            policy = {"policy_id":"lfw_quality_adaptive_v1","global_balanced_threshold":float(threshold),
                "global_conservative_threshold":summary["conservative_threshold"],"conservative_far_target":.01,
                "conservative_target_supported":summary["conservative_far_target_supported"],**quality_policy,
                "minimum_quality_rule":{"recapture_required":True,"warning_codes":["blur","brightness","contrast","crop_area"]},
                "fallback":"global balanced threshold; POOR threshold never below global; hard warning => RECAPTURE_REQUIRED"}
            calibration_valid = summary["unique_score_count"] > 1 and summary["auc"] > .5
            validation_results[key] = {"feature":feat,"algorithm":algorithm,"threshold":float(threshold),
                "validation":summary,"threshold_policy":policy,"calibration_valid":bool(calibration_valid),
                "validation_trials":len(val_trials),"genuine_trials":int(sum(vy)),"impostor_trials":len(vy)-int(sum(vy)),
                "parameters":params}
            validation_curves[key] = [{"threshold":float(t),"far":_threshold_rates(np.asarray(vy),np.asarray(vs),float(t))[0],
                "frr":_threshold_rates(np.asarray(vy),np.asarray(vs),float(t))[1]} for t in np.unique(np.r_[vs,threshold])]
            base.dump_csv(run_dir / f"validation_trials_{key}.csv", val_trials)
            base.dump_csv(run_dir / f"validation_roc_{key}.csv", [{"threshold":p["threshold"],"far":p["far"],"frr":p["frr"],"tpr":p["tpr"]} for p in summary["roc"]])
            artifact = write_artifact(model,key,feat,algorithm,params,threshold,policy,summary,split,run_id,pair_stats,base.PAIR_FEATURES[feat][0])
            joblib.dump(artifact,run_dir / "models" / f"{key}.joblib",compress=3)
            base.atomic_json(run_dir / f"validation_{key}.json",validation_results[key])
            print(f"validated={key} auc={summary['auc']:.4f} hter={summary['balanced']['hter']:.4f} valid={calibration_valid}",flush=True)
        except Exception as exc:
            validation_results[key] = {"feature":feat,"algorithm":algorithm,"error":f"{type(exc).__name__}: {exc}"}
            base.atomic_json(run_dir / f"failure_{key}.json",validation_results[key])
            print(f"FAILED {key}: {type(exc).__name__}: {exc}",flush=True)
        finally:
            (run_dir / f".train_{key}.npy").unlink(missing_ok=True)
            gc.collect()

    calibrated = [k for k,v in validation_results.items() if "error" not in v and v["calibration_valid"]]
    selected = min(calibrated,key=lambda k:(validation_results[k]["validation"]["balanced"]["hter"],
        validation_results[k]["validation"]["balanced"]["far"],k)) if calibrated else None
    # Freeze every validation threshold before the first test prediction.
    base.atomic_json(run_dir / "thresholds_frozen_before_test.json", {"selected_candidate":selected,
        "selection_cohort":"validation only","thresholds":{k:v["threshold"] for k,v in validation_results.items() if "threshold" in v},
        "test_scoring_started_utc":datetime.now(timezone.utc).isoformat()})
    comparison = {}
    selected_test = None
    for key, val in validation_results.items():
        if "error" in val:
            comparison[key] = {"error":val["error"]}; continue
        try:
            artifact_path = run_dir / "models" / f"{key}.joblib"
            artifact = joblib.load(artifact_path)
            test_trials = base.score_trials(artifact["model"],features,test_specs,val["feature"])
            metrics = base.trial_metrics(test_trials,val["threshold"])
            if selected == key: selected_test = test_trials
            base.dump_csv(run_dir / f"test_trials_{key}.csv",test_trials)
            comparison[key] = {"feature":val["feature"],"algorithm":val["algorithm"],
                "calibration_valid":val["calibration_valid"],"validation":val["validation"],
                "threshold":val["threshold"],"test":metrics}
            base.atomic_json(run_dir / f"test_{key}.json",metrics)
            base.dump_csv(run_dir / f"test_roc_{key}.csv", [{"threshold":p["threshold"],"far":p["far"],"frr":p["frr"],"tpr":p["tpr"]} for p in metrics["roc"]])
            artifact["result"]["test_scored"] = True
            at = metrics["at_frozen_threshold"]
            artifact["result"]["test_metrics"] = {"accuracy":at["accuracy"],"auc":metrics["auc"],"far":at["far"],"frr":at["frr"],
                "eer":metrics["eer"],"eer_threshold":metrics["eer_threshold"],"confusion_matrix":at["confusion_matrix"],
                "genuine_trials":at["genuine_trials"],"impostor_trials":at["impostor_trials"]}
            artifact["artifact_metadata"]["result"] = artifact["result"]
            joblib.dump(artifact,artifact_path,compress=3)
        except Exception as exc:
            comparison[key] = {"error":f"{type(exc).__name__}: {exc}"}
            print(f"TEST FAILED {key}: {type(exc).__name__}: {exc}",flush=True)
        finally: gc.collect()

    try:
        orl_trials = base.score_trials(orl["model"],features,test_specs,"combined")
        baseline = base.trial_metrics(orl_trials,orl["threshold"])
        comparison["orl_baseline"] = {"threshold":orl["threshold"],"threshold_is_original":True,
            "model_id":"orl_face_combined_svm_run_20261107T160315856420Z","test":baseline}
        base.dump_csv(run_dir / "test_trials_orl_baseline.csv",orl_trials)
    except Exception as exc:
        comparison["orl_baseline"] = {"error":f"{type(exc).__name__}: {exc}"}

    if selected and selected_test is not None:
        policy = validation_results[selected]["threshold_policy"]
        thresholds = {k:v["threshold"] for k,v in policy["categories"].items()}
        labels, scores = [], []
        for row in selected_test:
            category = quality_category(row["quality"],policy["quality_boundaries"])
            hard = minimum_quality_failure(row["quality"])
            row["quality_category"] = category
            row["threshold_used_adaptive"] = None if hard else thresholds.get(category,validation_results[selected]["threshold"])
            row["adaptive_decision"] = "RECAPTURE_REQUIRED" if hard else ("ACCEPTED" if row["score"] >= row["threshold_used_adaptive"] else "REJECTED")
            if not hard: labels.append(row["label"]); scores.append(row["score"])
        if len(set(labels)) == 2:
            adaptive = score_summary(labels,scores)
            adaptive["thresholds_frozen_from_validation"] = thresholds
            comparison[selected]["test_adaptive_policy"] = adaptive
        base.dump_csv(run_dir / f"test_trials_{selected}.csv",selected_test)
        base.atomic_json(run_dir / "adaptive_threshold_policy.json",policy)

    base.atomic_json(run_dir / "validation_far_frr_curves.json",validation_curves)
    base.atomic_json(run_dir / "comparison.json",{"selected_candidate":selected,"selection_cohort":"validation only",
        "exploratory":split["exploratory"],"activation_prohibited":split["activation_prohibited"],"results":comparison})
    base.dump_csv(run_dir / "comparison.csv",[{"candidate":k,"feature":v.get("feature"),"algorithm":v.get("algorithm"),
        "validation_hter":v.get("validation",{}).get("balanced",{}).get("hter"),"calibration_valid":v.get("calibration_valid"),
        "threshold":v.get("threshold"),"test_accuracy":v.get("test",{}).get("at_frozen_threshold",{}).get("accuracy"),
        "test_auc":v.get("test",{}).get("auc"),"test_far":v.get("test",{}).get("at_frozen_threshold",{}).get("far"),
        "test_frr":v.get("test",{}).get("at_frozen_threshold",{}).get("frr"),"test_eer":v.get("test",{}).get("eer"),"error":v.get("error")}
        for k,v in comparison.items()])
    base.plot_report(run_dir,comparison,validation_curves,selected or "")
    import matplotlib.pyplot as plt
    candidates = [k for k in comparison if k != "orl_baseline" and "test" in comparison[k]]
    if candidates:
        fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True, sharey=True)
        for ax, key in zip(axes.flat, candidates):
            hist = comparison[key]["test"]["histogram"]
            edges = np.asarray(hist["edges"])
            centers = (edges[:-1] + edges[1:]) / 2
            width = edges[1] - edges[0]
            ax.bar(centers - width / 4, hist["genuine"], width=width / 2, label="Genuine", color="#4e8fd7", alpha=.8)
            ax.bar(centers + width / 4, hist["impostor"], width=width / 2, label="Impostor", color="#bd9e62", alpha=.8)
            ax.set_title(key + (" · selected by validation" if key == selected else ""), fontsize=9)
            ax.grid(axis="y", alpha=.2)
        axes[-1, 0].set_xlabel("Gallery mean score")
        axes[-1, 1].set_xlabel("Gallery mean score")
        axes[0, 0].set_ylabel("Test trial count")
        axes[1, 0].set_ylabel("Test trial count")
        axes[2, 0].set_ylabel("Test trial count")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("LFW held-out genuine and impostor score distributions")
        fig.tight_layout()
        fig.savefig(run_dir / "plots" / "test_score_distributions.png", dpi=160)
        plt.close(fig)

    production_after = {"database_sha256":sha256(DB_PATH) if DB_PATH.exists() else None,
        "orl_artifact_sha256":sha256(base.PRODUCTION_ARTIFACT),"active_pointer_sha256":sha256(base.ACTIVE_POINTER)}
    preservation = {"database_before":db_hash_before,"database_after":production_after["database_sha256"],
        "database_unchanged_by_run":db_hash_before==production_after["database_sha256"],
        "orl_artifact_before":orl_hash_before,"orl_artifact_after":production_after["orl_artifact_sha256"],
        "orl_artifact_unchanged":orl_hash_before==production_after["orl_artifact_sha256"],
        "active_pointer_before":active_hash_before,"active_pointer_after":production_after["active_pointer_sha256"],
        "active_pointer_unchanged":active_hash_before==production_after["active_pointer_sha256"]}
    base.atomic_json(run_dir / "production_preservation.json",preservation)
    artifact_hashes={p.name:sha256(p) for p in (run_dir/"models").glob("*.joblib")}
    base.atomic_json(run_dir / "candidate_artifact_hashes.json",artifact_hashes)
    summary={"run_id":run_id,"source_run_id":source_run_id,"run_dir":str(run_dir),"selected_candidate":selected,
        "split_counts":run_metadata["identity_split_counts"],"training_pairs":pair_stats,
        "models_succeeded":[k for k,v in validation_results.items() if "error" not in v],
        "models_failed":{k:v["error"] for k,v in validation_results.items() if "error" in v},
        "calibration_invalid":[k for k,v in validation_results.items() if v.get("calibration_valid") is False],
        "exploratory":split["exploratory"],"activation_prohibited":split["activation_prohibited"],
        "production_preservation":preservation,"candidate_artifact_sha256":artifact_hashes,
        "training_pair_matrix_mib_max":round(PAIR_CAP*2*16221*4/1024**2,2)}
    base.atomic_json(run_dir / "final_summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()

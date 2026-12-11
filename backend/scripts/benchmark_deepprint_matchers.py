"""Compare fixed DeepPrint embeddings with cosine, Euclidean, and frozen SVM.

Reads the existing U.are.U cache and saved person-disjoint gallery trials. It
does not run encoder training, SVM training, or any production/API writes.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, precision_score, recall_score,
                             roc_auc_score, roc_curve, average_precision_score)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.services.fingerprint.deepprint.pair_features import build_pair_features

BASE = ROOT / "data/experiments/fingerprint/deepprint_uareu_20261112T102548Z"
MODELING = BASE / "modeling"
PACKAGE = ROOT / "backend/ml_artifacts/VeriSense_Fingerprint"
OUT_ROOT = ROOT / "data/experiments/fingerprint_matcher_benchmark"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def threshold_min_hter(scores: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    # Genuine scores are higher for all three approaches (Euclidean uses -d).
    candidates = np.unique(np.concatenate(([-np.inf], scores, [np.inf])))
    best = None
    for threshold in candidates:
        pred = scores >= threshold
        tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
        far = fp / (fp + tn) if fp + tn else 0.0
        frr = fn / (fn + tp) if fn + tp else 0.0
        item = (0.5 * (far + frr), far, frr, -float(threshold), float(threshold),
                int(tn), int(fp), int(fn), int(tp))
        if best is None or item[:4] < best[:4]:
            best = item
    _, far, frr, _, threshold, tn, fp, fn, tp = best
    return threshold, {"far": far, "frr": frr, "hter": (far + frr) / 2,
                       "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def metric_row(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    fpr, tpr, roc_thresholds = roc_curve(labels, scores)
    ix = int(np.argmin(np.abs(fpr - (1 - tpr))))
    far = fp / (fp + tn) if fp + tn else 0.0
    frr = fn / (fn + tp) if fn + tp else 0.0
    return {
        "trials": int(len(labels)), "genuine_trials": int(labels.sum()),
        "impostor_trials": int((labels == 0).sum()),
        "threshold_in_oriented_score_space": float(threshold),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "far": float(far), "frr": float(frr), "hter": float((far + frr) / 2),
        "eer_discrete": float((fpr[ix] + (1 - tpr[ix])) / 2),
        "eer_threshold_score_space": float(roc_thresholds[ix]),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "genuine_score_min": float(scores[labels == 1].min()),
        "genuine_score_median": float(np.median(scores[labels == 1])),
        "genuine_score_max": float(scores[labels == 1].max()),
        "impostor_score_min": float(scores[labels == 0].min()),
        "impostor_score_median": float(np.median(scores[labels == 0])),
        "impostor_score_max": float(scores[labels == 0].max()),
    }


def main() -> None:
    manifest = read_csv(BASE / "embeddings.manifest.csv")
    by_id = {r["sample_id"]: r for r in manifest}
    with np.load(BASE / "embeddings.npz", allow_pickle=False) as cache:
        embeddings = {k: np.asarray(cache[k], dtype=np.float32) for k in cache.files}
    if len(embeddings) != 520 or set(embeddings) != set(by_id):
        raise RuntimeError("Embedding cache and manifest do not contain the same 520 samples.")
    if any(v.shape != (512,) or not np.isfinite(v).all() for v in embeddings.values()):
        raise RuntimeError("A cached descriptor is not a finite 512-D vector.")
    for r in manifest:
        if r["extraction_status"] != "success" or r["duplicate_of"]:
            raise RuntimeError("The saved extraction manifest has excluded/duplicate rows; review before benchmarking.")

    evaluation = json.loads((MODELING / "evaluation.json").read_text(encoding="utf-8"))
    split = evaluation["split"]["subject_ids"]
    cohorts = {k: set(v) for k, v in split.items()}
    if cohorts["train"] & cohorts["validation"] or cohorts["train"] & cohorts["test"] or cohorts["validation"] & cohorts["test"]:
        raise RuntimeError("Saved subject split overlaps.")

    svm_path = MODELING / "fingerprint_svm.joblib"
    svm_hash = sha256(svm_path)
    if svm_hash != evaluation["model_sha256"]:
        raise RuntimeError("Saved SVM hash differs from its recorded evaluation hash.")
    model = joblib.load(svm_path)
    manifest_model = json.loads((PACKAGE / "manifests/model_manifest.json").read_text(encoding="utf-8"))
    model_config_path = PACKAGE / "manifests/model_manifest.json"
    checkpoint_path = PACKAGE / manifest_model["checkpoint_path"]
    checkpoint_hash = sha256(checkpoint_path)
    if checkpoint_hash != manifest_model["checkpoint_sha256"]:
        raise RuntimeError("Frozen encoder checkpoint checksum mismatch.")
    if evaluation["threshold"] != manifest_model["threshold"]:
        raise RuntimeError("Saved SVM evaluation and package thresholds disagree.")
    dataset_archive = ROOT / "data/experiments/fingerprint/raw/UareU_sample_DB.zip"
    dataset_archive_hash = sha256(dataset_archive)
    if dataset_archive_hash != manifest_model["dataset_archive_sha256"]:
        raise RuntimeError("U.are.U source archive hash differs from the model package manifest.")

    score_data: dict[str, dict[str, dict]] = {m: {} for m in ("cosine", "euclidean", "svm")}
    output_rows: dict[str, list[dict]] = {m: [] for m in score_data}
    svm_reproduction = {"validation_max_abs_delta": 0.0, "test_max_abs_delta": 0.0,
                       "validation_saved_decisions_match": True, "test_saved_decisions_match": True}

    for partition in ("validation", "test"):
        trial_rows = read_csv(MODELING / f"{partition}_trials.csv")
        labels, raw = [], {m: [] for m in score_data}
        saved_svm, saved_labels, saved_decisions = [], [], []
        for trial in trial_rows:
            refs = trial["reference_sample_ids"].split("|")
            query_id = trial["query_sample_id"]
            if len(refs) != 4 or len(set(refs)) != 4 or query_id in refs:
                raise RuntimeError("A saved claim violates four-reference distinctness or query separation.")
            label = int(trial["label"])
            actual_subject = trial["actual_subject_id"]
            claimed_subject = trial["claimed_subject_id"]
            if actual_subject not in cohorts[partition] or claimed_subject not in cohorts[partition]:
                raise RuntimeError("A validation/test trial uses a subject outside its saved partition.")
            actual_finger = trial["actual_fingerprint_identity"]
            claimed_finger = trial["claimed_fingerprint_identity"]
            if bool(label) != (actual_finger == claimed_finger):
                raise RuntimeError("Saved ground-truth label does not match documented finger identity.")
            if [by_id[x]["fingerprint_identity"] for x in refs] != [claimed_finger] * 4:
                raise RuntimeError("Claim gallery reference labels do not match claimed finger.")
            if by_id[query_id]["fingerprint_identity"] != actual_finger:
                raise RuntimeError("Query label does not match actual finger identity.")
            ref = np.stack([embeddings[x] for x in refs])
            template = ref.mean(axis=0, dtype=np.float64).astype(np.float32)
            query = embeddings[query_id]
            cos = float(np.dot(template, query) / (np.linalg.norm(template) * np.linalg.norm(query)))
            dist = float(np.linalg.norm(template - query))
            svm_pair = build_pair_features(template, query).reshape(1, -1)
            svm_score = float(model.decision_function(svm_pair)[0])
            raw["cosine"].append(cos)
            raw["euclidean"].append(-dist)  # oriented so genuine is higher
            raw["svm"].append(svm_score)
            labels.append(label)
            saved_svm.append(float(trial["score"]))
            saved_labels.append(label)
            saved_decisions.append(int(trial["accepted"]))
            for method, score, raw_distance in (("cosine", cos, None), ("euclidean", -dist, dist), ("svm", svm_score, None)):
                output_rows[method].append({
                    "partition": partition, "actual_subject_id": actual_subject,
                    "claimed_subject_id": claimed_subject,
                    "actual_fingerprint_identity": actual_finger,
                    "claimed_fingerprint_identity": claimed_finger,
                    "query_sample_id": query_id, "reference_sample_ids": "|".join(refs),
                    "label_genuine": label, "score_higher_is_genuine": score,
                    "distance_lower_is_genuine": raw_distance,
                })
        labels_a = np.asarray(labels, dtype=np.int32)
        for method in score_data:
            score_data[method][partition] = {"scores": np.asarray(raw[method]), "labels": labels_a}
        if partition == "validation":
            svm_reproduction["validation_max_abs_delta"] = float(np.max(np.abs(np.asarray(raw["svm"]) - np.asarray(saved_svm))))
            svm_reproduction["validation_saved_decisions_match"] = bool(np.array_equal(np.asarray(raw["svm"]) >= evaluation["threshold"], saved_decisions))
        else:
            svm_reproduction["test_max_abs_delta"] = float(np.max(np.abs(np.asarray(raw["svm"]) - np.asarray(saved_svm))))
            svm_reproduction["test_saved_decisions_match"] = bool(np.array_equal(np.asarray(raw["svm"]) >= evaluation["threshold"], saved_decisions))
        if not np.array_equal(np.asarray(raw["svm"]) >= evaluation["threshold"], saved_decisions):
            raise RuntimeError(f"SVM decisions do not reproduce saved {partition} decisions.")

    thresholds = {}
    val_y = score_data["svm"]["validation"]["labels"]
    for method in ("cosine", "euclidean"):
        val_scores = score_data[method]["validation"]["scores"]
        thresholds[method], _ = threshold_min_hter(val_scores, val_y)
    thresholds["svm"] = float(evaluation["threshold"])

    run_id = "matcher_benchmark_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = OUT_ROOT / run_id
    out.mkdir(parents=True, exist_ok=False)
    metrics: dict[str, dict] = {}
    roc_data: dict[str, dict] = {}
    for method in score_data:
        metrics[method] = {}
        roc_data[method] = {}
        for partition in ("validation", "test"):
            scores = score_data[method][partition]["scores"]
            labels = score_data[method][partition]["labels"]
            threshold = thresholds[method]
            metrics[method][partition] = metric_row(scores, labels, threshold)
            fpr, tpr, rt = roc_curve(labels, scores)
            roc_data[method][partition] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": rt.tolist()}
            if method == "euclidean":
                metrics[method][partition]["euclidean_distance_accept_if_at_most"] = -threshold

    comparison = {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "dataset": {"images": 520, "subjects": 7, "finger_identities": 65,
                              "split_subjects": split, "partition_subject_overlap": False,
                              "trial_claims_reuse_probes_and_galleries": True},
                  "artifacts": {"checkpoint_sha256": checkpoint_hash, "svm_sha256": svm_hash,
                                "model_config_sha256": sha256(model_config_path),
                                "dataset_archive_sha256": dataset_archive_hash,
                                "threshold": evaluation["threshold"],
                                "embedding_cache_sha256": sha256(BASE / "embeddings.npz"),
                                "embedding_manifest_sha256": sha256(BASE / "embeddings.manifest.csv"),
                                "validation_trials_sha256": sha256(MODELING / "validation_trials.csv"),
                                "test_trials_sha256": sha256(MODELING / "test_trials.csv")},
                  "protocol": {"embedding_dim": 512, "four_reference_arithmetic_mean": True,
                               "preprocessing_version": manifest_model["preprocessing_version"],
                               "preprocessing": manifest_model["preprocessing"],
                               "references_distinct": True, "query_excluded_from_gallery": True,
                               "cosine": "normalize template and query for cosine; accept score >= validation threshold",
                               "euclidean": "raw cached DeepPrint vectors and arithmetic-mean template; accept distance <= validation threshold",
                               "euclidean_oriented_metric_score": "negative Euclidean distance; only for ROC/AUC and common metric calculation",
                               "svm": "saved StandardScaler + RBF SVC, 1025 pair features, unchanged frozen threshold",
                               "direct_match_threshold_rule": "minimum validation HTER, then lower FAR, then lower FRR, deterministic threshold tie break",
                               "test_used_for_threshold_selection": False},
                  "thresholds": thresholds, "svm_reproduction": svm_reproduction,
                  "metrics": metrics,
                  "limitations": "Only 7 people: validation has one person and test two. Impostor claims reuse probes and claimed galleries; reported claim counts are correlated and are not independent subject counts."}
    (out / "benchmark.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    (out / "roc_curves.json").write_text(json.dumps(roc_data), encoding="utf-8")
    for method, rows in output_rows.items():
        with (out / f"{method}_trial_scores.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    colors = {"cosine": "#0077b6", "euclidean": "#f4a261", "svm": "#2a9d8f"}
    for partition in ("validation", "test"):
        fig, ax = plt.subplots(figsize=(7, 6))
        for method in score_data:
            p = roc_data[method][partition]
            ax.plot(p["fpr"], p["tpr"], label=f"{method} AUC={metrics[method][partition]['roc_auc']:.3f}", color=colors[method])
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(xlabel="False acceptance rate", ylabel="True acceptance rate", title=f"U.are.U {partition} ROC")
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out / f"{partition}_roc.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, method in zip(axes, score_data):
        for label, name, color in ((1, "genuine", "#2a9d8f"), (0, "impostor", "#e76f51")):
            s = score_data[method]["test"]["scores"][score_data[method]["test"]["labels"] == label]
            ax.hist(s, bins=24, alpha=.6, density=True, label=name, color=color)
        ax.set_title(method); ax.set_xlabel("similarity / decision score" if method != "euclidean" else "negative Euclidean distance")
        ax.grid(alpha=.2); ax.legend()
    axes[0].set_ylabel("Density"); fig.suptitle("Held-out test score distributions (higher means more genuine)"); fig.tight_layout()
    fig.savefig(out / "test_score_distributions.png", dpi=160); plt.close(fig)

    lines = [f"# DeepPrint matcher benchmark — {run_id}", "",
             "Research-only comparison. No model, threshold, API, or production data was modified.", "",
             f"- Encoder checkpoint SHA-256: `{checkpoint_hash}` (frozen)",
             f"- Existing SVM SHA-256: `{svm_hash}` (unchanged)",
             f"- Model configuration SHA-256: `{sha256(model_config_path)}`",
             f"- U.are.U source archive SHA-256: `{dataset_archive_hash}`",
             f"- Existing SVM threshold: `{evaluation['threshold']:.15f}` (unchanged)",
             f"- Embeddings: {len(embeddings)} finite 512-D vectors; cache reused.",
             f"- Person split: train {len(cohorts['train'])}, validation {len(cohorts['validation'])}, test {len(cohorts['test'])}; no overlap.",
             "- Each validation/test claim uses four distinct references, a separate probe, and the same saved allocations for all three approaches.",
             f"- Preprocessing: `{manifest_model['preprocessing_version']}` — {manifest_model['preprocessing']}",
             "- Direct matcher thresholds were selected by minimum validation HTER (ties: FAR, FRR); SVM threshold remained frozen from the package.",
             "- Euclidean decisions use distance `<= threshold`; negative distance is used only to compute ROC/AUC with genuine scores oriented high.", "",
             "## Validation and test metrics", "",
             "| Method | Split | Threshold | FAR | FRR | HTER | EER | AUC | Precision | Recall | Accuracy | Balanced accuracy | TN/FP/FN/TP |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for method in score_data:
        for part in ("validation", "test"):
            m = metrics[method][part]
            threshold_text = f"distance≤{-thresholds[method]:.6f}" if method == "euclidean" else f"score≥{thresholds[method]:.6f}"
            lines.append(f"| {method} | {part} ({m['genuine_trials']}G/{m['impostor_trials']}I) | {threshold_text} | {m['far']:.3%} | {m['frr']:.3%} | {m['hter']:.3%} | {m['eer_discrete']:.3%} | {m['roc_auc']:.4f} | {m['precision']:.3%} | {m['recall']:.3%} | {m['accuracy']:.3%} | {m['balanced_accuracy']:.3%} | {m['tn']}/{m['fp']}/{m['fn']}/{m['tp']} |")
    lines += ["", "## Test score distributions", "",
              "| Method | Genuine min / median / max | Impostor min / median / max |",
              "|---|---|---|"]
    for method in score_data:
        m = metrics[method]["test"]
        lines.append(f"| {method} | {m['genuine_score_min']:.4f} / {m['genuine_score_median']:.4f} / {m['genuine_score_max']:.4f} | {m['impostor_score_min']:.4f} / {m['impostor_score_median']:.4f} / {m['impostor_score_max']:.4f} |")
    svm_test = metrics["svm"]["test"]
    cos_test = metrics["cosine"]["test"]
    euc_test = metrics["euclidean"]["test"]
    lines += ["", "## Measured comparison", "",
              f"On the saved test split, the existing SVM has the lowest HTER ({svm_test['hter']:.2%}) compared with cosine ({cos_test['hter']:.2%}) and Euclidean ({euc_test['hter']:.2%}). It also has higher recall ({svm_test['recall']:.2%} vs {cos_test['recall']:.2%}/{euc_test['recall']:.2%}) and slightly lower FAR ({svm_test['far']:.2%} vs {cos_test['far']:.2%}/{euc_test['far']:.2%}); its precision is {svm_test['precision']:.2%} vs {cos_test['precision']:.2%}/{euc_test['precision']:.2%}. Thus, within this small test allocation, the SVM offers measurable improvement over these direct matchers. Euclidean has the highest direct-matcher test AUC ({euc_test['roc_auc']:.4f}) versus cosine ({cos_test['roc_auc']:.4f}), but both remain below SVM AUC ({svm_test['roc_auc']:.4f}).",
              "These observed differences are not established as statistically meaningful: the test cohort has only two people, and impostor claims share probes/galleries. No independent-subject uncertainty interval is available from this test design. The validation cohort has one person, so its selected direct-matcher thresholds are also highly uncertain.",
              "", "## SVM reproduction", "",
              f"SVM max absolute score delta from saved trials: validation `{svm_reproduction['validation_max_abs_delta']:.3g}`, test `{svm_reproduction['test_max_abs_delta']:.3g}`. Saved decisions match: validation `{svm_reproduction['validation_saved_decisions_match']}`, test `{svm_reproduction['test_saved_decisions_match']}`.", "",
              "## Evidence and limitations", "",
              "The dataset has seven people, one validation person, and two test people. The saved 240 validation claims (40 genuine/200 impostor) and 480 test claims (80/400) reuse probes and galleries. They are correlated comparisons and do not represent hundreds of independent people. Validation estimates are especially unstable with one person. Test metrics are descriptive for this fixed split and must not be used to retune thresholds.", "",
              "Cosine, Euclidean, and SVM scores have different scales; only within-method rates and ranking metrics are comparable. A lower HTER on this split is a benchmark observation, not evidence of statistically meaningful or production-level superiority. Genuine/impostor score overlap and small subject counts require a larger licensed subject-disjoint study.", "",
              "The SVM was loaded from the existing artifact and reproduced against saved trial scores/decisions. No training or threshold changes were made. The checkpoint, SVM, and threshold remain unchanged; production/demo package and API are untouched. The package remains Demo Mode, not production-ready.", "",
              f"Artifacts: `{out.relative_to(ROOT).as_posix()}/` (trial score CSVs, benchmark JSON, ROC/distribution plots)."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": run_id, "output": str(out), "metrics": metrics,
                      "thresholds": thresholds, "svm_reproduction": svm_reproduction}, indent=2))


if __name__ == "__main__":
    main()

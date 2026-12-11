"""Train and calibrate SVM candidates from a verified embedding cache.

Expected manifest columns include sample_id,subject_id,finger_id,impression_id.
NPZ keys are sample IDs, and values are embeddings created by the official
verified DeepPrint runtime. This script does not train the encoder.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from app.services.fingerprint.deepprint.dataset import split_subjects
from app.services.fingerprint.deepprint.research import select_conservative_threshold, select_min_hter, train_svm, trials_for_partition


def read_manifest(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def usable_rows(rows):
    usable = []
    for row in rows:
        readable = row.get("readable", "true")
        readable = readable if isinstance(readable, bool) else str(readable).strip().lower() in {"true", "1", "yes"}
        if readable and not row.get("duplicate_of") and row.get("subject_id") and row.get("finger_id") and row.get("impression_id"):
            usable.append(row)
    return usable


def evaluate(model, x, y, threshold):
    scores = model.decision_function(x)
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    fpr, tpr, thresholds = roc_curve(y, scores)
    eer_index = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return {"trials": len(y), "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "precision": float(precision_score(y, predictions, zero_division=0)),
            "recall": float(recall_score(y, predictions, zero_division=0)),
            "f1": float(f1_score(y, predictions, zero_division=0)),
            "auc": float(roc_auc_score(y, scores)), "eer": float((fpr[eer_index] + (1 - tpr[eer_index])) / 2),
            "eer_threshold": float(thresholds[eer_index]), "far": float(fp / max(fp + tn, 1)),
            "frr": float(fn / max(fn + tp, 1)),
            "hter": float(0.5 * (fp / max(fp + tn, 1) + fn / max(fn + tp, 1))),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("embeddings", type=Path, help="NPZ keyed by manifest sample_id")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    rows = usable_rows(read_manifest(args.manifest))
    if not rows:
        raise SystemExit("No readable, labeled, nonduplicate impressions are available for training.")
    with np.load(args.embeddings, allow_pickle=False) as cache:
        embeddings = {key: np.asarray(cache[key], dtype=np.float32) for key in cache.files}
    split = split_subjects(rows, seed=args.seed)
    by_partition = {name: [row for row in rows if row.get("subject_id") in ids]
                    for name, ids in split["subject_ids"].items()}
    if not all(by_partition.values()):
        raise SystemExit("At least one identity partition has no rows; refusing to train.")
    val_candidates = []
    candidate_rows = []
    selected_train_x = selected_train_y = selected_train_meta = None
    for aggregation in ("mean", "normalized_mean", "medoid"):
        train_x, train_y, train_meta = trials_for_partition(by_partition["train"], embeddings,
                                                             seed=args.seed, aggregation=aggregation)
        val_x, val_y, val_meta = trials_for_partition(by_partition["validation"], embeddings,
                                                       seed=args.seed + 1, aggregation=aggregation)
        grid = [(kernel, c, gamma) for kernel in ("linear", "rbf") for c in (0.1, 1.0, 10.0)
                for gamma in (("scale",) if kernel == "linear" else ("scale", 0.01, 0.1))]
        for kernel, c, gamma in grid:
            model = train_svm(train_x, train_y, kernel=kernel, c=c, gamma=gamma)
            val_scores = model.decision_function(val_x)
            operating = select_min_hter(val_scores, val_y)
            val_metrics = evaluate(model, val_x, val_y, operating["threshold"])
            row = {"aggregation": aggregation, "kernel": kernel, "C": c, "gamma": gamma,
                   "threshold": operating["threshold"], "validation_hter": val_metrics["hter"],
                   "validation_far": val_metrics["far"], "validation_frr": val_metrics["frr"],
                   "validation_auc": val_metrics["auc"], "validation_eer": val_metrics["eer"],
                   "validation_accuracy": val_metrics["accuracy"], "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
                   "validation_genuine_trials": int(val_y.sum()),
                   "validation_impostor_trials": int((val_y == 0).sum())}
            candidate_rows.append(row)
            val_candidates.append((operating["hter"], val_metrics["far"], val_metrics["frr"],
                                   aggregation, kernel, c, gamma, model, operating, val_metrics,
                                   train_x, train_y, train_meta, val_x, val_y, val_meta, val_scores))
    (_, _, _, aggregation, kernel, c, gamma, model, operating, val_metrics,
     selected_train_x, selected_train_y, selected_train_meta,
     frozen_val_x, frozen_val_y, val_meta, val_scores) = min(val_candidates, key=lambda x: x[:7])
    conservative = select_conservative_threshold(val_scores, frozen_val_y)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "validation_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidate_rows[0]))
        writer.writeheader()
        writer.writerows(candidate_rows)
    thresholds = {"selected_aggregation": aggregation, "selected_kernel": kernel, "C": c, "gamma": gamma,
                  "threshold": operating["threshold"], "selection_rule": "minimum validation HTER, then FAR, FRR, then fixed config order",
                  "validation_metrics": val_metrics, "sealed_test_scored_after_freeze": True}
    (args.out / "thresholds_frozen_before_test.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    def save_pair_manifest(path, metadata, labels):
        with path.open("w", newline="", encoding="utf-8") as stream:
            fields = list(metadata[0]) + ["label"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row, label in zip(metadata, labels):
                writer.writerow({**row, "reference_sample_ids": "|".join(row["reference_sample_ids"]), "label": int(label)})
    save_pair_manifest(args.out / "training_pair_manifest.csv", selected_train_meta, selected_train_y)
    # The sealed test partition is opened only after model, aggregation and threshold are frozen.
    test_x, test_y, test_meta = trials_for_partition(by_partition["test"], embeddings,
                                                      seed=args.seed + 2, aggregation=aggregation)
    test_scores = model.decision_function(test_x)
    test_metrics = evaluate(model, test_x, test_y, operating["threshold"])
    model_path = args.out / "fingerprint_svm.joblib"
    joblib.dump(model, model_path)
    def save_trials(path, metadata, scores, labels):
        with path.open("w", newline="", encoding="utf-8") as stream:
            columns = list(metadata[0]) + ["score", "threshold", "accepted"]
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row, score, label in zip(metadata, scores, labels):
                writer.writerow({**row, "reference_sample_ids": "|".join(row["reference_sample_ids"]),
                                 "score": float(score), "threshold": operating["threshold"],
                                 "accepted": int(float(score) >= operating["threshold"]), "label": int(label)})
    save_trials(args.out / "validation_trials.csv", val_meta, val_scores, frozen_val_y)
    save_trials(args.out / "test_trials.csv", test_meta, test_scores, test_y)
    report = {"status": "research_candidate_not_deployment_approval", "seed": args.seed,
              "split": split, "training_trials": len(train_y), "training_genuine": int(train_y.sum()),
              "training_impostor": int((train_y == 0).sum()), "embedding_dimension": int(next(iter(embeddings.values())).size),
              "pair_dimension": int(train_x.shape[1]), "aggregation_strategy": aggregation,
              "kernel": kernel, "C": c, "gamma": gamma,
              "selection": "validation HTER, then FAR, then FRR", "threshold": operating["threshold"],
              "validation": val_metrics, "conservative_validation_point": conservative, "test": test_metrics,
              "test_cohort_was_not_used_for_selection": True,
              "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "validation_candidate_count": len(candidate_rows),
              "candidate_results_path": str((args.out / "validation_candidates.csv").resolve()),
              "training_pair_manifest_path": str((args.out / "training_pair_manifest.csv").resolve()),
              "limitations": "The source archive has only seven people and 65 fingers. Person-disjoint validation and test cohorts are small; test trial claims reuse probes and galleries and are exploratory, not deployment calibration."}
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

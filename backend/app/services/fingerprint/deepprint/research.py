"""Reproducible classical SVM training/evaluation over verified embeddings.

The function accepts only externally extracted embeddings plus an explicit
identity manifest. It never trains or alters the DeepPrint encoder.
"""
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .pair_features import build_pair_features
from .template_builder import aggregate_references


def trials_for_partition(rows: list[dict], embeddings: dict[str, np.ndarray], *, seed: int,
                         aggregation: str = "normalized_mean", impostor_claims: int = 5) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Build four-reference gallery claims without crossing subject partitions."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    subjects_by_identity = {}
    for row in rows:
        identity, subject, sample_id = row.get("fingerprint_identity"), row.get("subject_id"), row.get("sample_id")
        if not identity or not subject or not sample_id or sample_id not in embeddings:
            continue
        vector = np.asarray(embeddings[sample_id]).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            continue
        grouped[identity].append(row)
        subjects_by_identity[identity] = subject
    identities = sorted(k for k, v in grouped.items() if len(v) >= 5)
    if len(identities) < 2:
        raise ValueError("At least two fingerprint identities with four references and one probe are required.")
    rng = random.Random(seed)
    templates = {}
    reference_sample_ids = {}
    queries = []
    for identity in identities:
        samples = sorted(grouped[identity], key=lambda row: (row.get("impression_id") or "", row["sample_id"]))
        refs = samples[:4]
        reference_sample_ids[identity] = [x["sample_id"] for x in refs]
        templates[identity] = aggregate_references(np.stack([embeddings[x["sample_id"]] for x in refs]), aggregation)
        for query in samples[4:]:
            queries.append((identity, query))
    dimensions = next(iter(templates.values())).size
    x, y, metadata = [], [], []
    for actual_identity, query in queries:
        probe = np.asarray(embeddings[query["sample_id"]], dtype=np.float32)
        claims = [(actual_identity, 1)]
        impostors = [identity for identity in identities if identity != actual_identity]
        rng.shuffle(impostors)
        claims.extend((identity, 0) for identity in impostors[:impostor_claims])
        for claimed_identity, label in claims:
            features = build_pair_features(templates[claimed_identity], probe)
            if features.size != 2 * dimensions + 1:
                raise RuntimeError("Pair-feature dimension does not match embedding dimension.")
            x.append(features)
            y.append(label)
            metadata.append({"actual_subject_id": subjects_by_identity[actual_identity],
                             "claimed_subject_id": subjects_by_identity[claimed_identity],
                             "actual_fingerprint_identity": actual_identity,
                             "claimed_fingerprint_identity": claimed_identity,
                             "reference_sample_ids": reference_sample_ids[claimed_identity],
                             "query_sample_id": query["sample_id"], "label": label})
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int8), metadata


def train_svm(train_x: np.ndarray, train_y: np.ndarray, *, kernel: str, c: float, gamma: str | float = "scale"):
    if kernel not in {"linear", "rbf"}:
        raise ValueError("kernel must be linear or rbf")
    if set(np.asarray(train_y).tolist()) != {0, 1}:
        raise ValueError("Training labels must contain genuine=1 and impostor=0 classes.")
    model = make_pipeline(StandardScaler(), SVC(kernel=kernel, C=c, gamma=gamma, class_weight="balanced"))
    return model.fit(train_x, train_y)


def select_min_hter(scores: np.ndarray, labels: np.ndarray) -> dict:
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    if scores.shape != labels.shape or not np.isfinite(scores).all() or set(labels.tolist()) != {0, 1}:
        raise ValueError("Finite scores and both validation labels are required.")
    candidates = np.unique(scores)
    candidates = np.r_[np.nextafter(candidates.min(), -np.inf), candidates, np.nextafter(candidates.max(), np.inf)]
    results = []
    for threshold in candidates:
        predicted = scores >= threshold
        far = float(np.mean(predicted[labels == 0]))
        frr = float(np.mean(~predicted[labels == 1]))
        results.append((0.5 * (far + frr), far, frr, float(threshold)))
    hter, far, frr, threshold = min(results)
    fpr_curve, tpr_curve, roc_thresholds = roc_curve(labels, scores)
    eer_index = int(np.argmin(np.abs(fpr_curve - (1.0 - tpr_curve))))
    return {"threshold": threshold, "far": far, "frr": frr, "hter": hter,
            "auc": float(roc_auc_score(labels, scores)),
            "eer": float((fpr_curve[eer_index] + (1.0 - tpr_curve[eer_index])) / 2.0),
            "eer_threshold": float(roc_thresholds[eer_index])}


def select_conservative_threshold(scores: np.ndarray, labels: np.ndarray, target_far: float = 0.01) -> dict:
    """Select lowest-FRR validation threshold meeting an empirical FAR target."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    negatives = labels == 0
    positives = labels == 1
    if not negatives.any() or not positives.any() or not np.isfinite(scores).all():
        raise ValueError("Both finite validation classes are required.")
    candidates = np.r_[np.nextafter(scores.max(), np.inf), np.unique(scores)[::-1]]
    eligible = []
    for threshold in candidates:
        prediction = scores >= threshold
        far = float(prediction[negatives].mean())
        frr = float((~prediction[positives]).mean())
        if far <= target_far:
            eligible.append((frr, far, -float(threshold), float(threshold)))
    frr, far, _, threshold = min(eligible)
    return {"threshold": threshold, "target_far": target_far, "validation_far": far,
            "validation_frr": frr, "impostor_trials": int(negatives.sum()),
            "population_far_guarantee": False}

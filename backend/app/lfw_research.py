"""Reproducible LFW classical face-verification experiment utilities.

This module contains no dataset download, production activation, or database writes.
"""
from __future__ import annotations

import itertools
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from scipy.special import expit


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".pgm"}
MIN_GALLERY_IMAGES = 6
GALLERY_REFERENCES = 3
GALLERY_PROBES = 3
MIN_CALIBRATION_IDENTITIES = 30


def discover_lfw_images(root: Path) -> list[dict]:
    """Find nested LFW images; the immediate image-containing directory is identity."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"LFW dataset directory does not exist: {root}")
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            rows.append({"identity": path.parent.name, "path": path,
                         "relative_path": path.relative_to(root).as_posix()})
    if not rows:
        raise ValueError(f"No supported image files were found below {root}.")
    return rows


def image_identity_counts(rows: list[dict]) -> dict:
    counts = Counter(row["identity"] for row in rows)
    return {
        "identity_count": len(counts),
        "image_count": sum(counts.values()),
        "distribution": {str(k): int(v) for k, v in sorted(Counter(counts.values()).items())},
        "single_image_identities": sorted(k for k, v in counts.items() if v == 1),
        "two_or_more_identities": sorted(k for k, v in counts.items() if v >= 2),
        "six_or_more_identities": sorted(k for k, v in counts.items() if v >= MIN_GALLERY_IMAGES),
    }


def duplicate_hash_groups(rows: list[dict]) -> dict[str, list[int]]:
    groups = {}
    for i, row in enumerate(rows):
        digest = row.get("source_sha256") or row.get("sha256")
        if digest:
            groups.setdefault(str(digest), []).append(i)
    return {digest: ids for digest, ids in groups.items() if len(ids) > 1}


def ground_truth_label(actual_subject_id: str, claimed_identity_id: str) -> int:
    """Ground truth comes from operator-provided identity annotations, never the model."""
    return int(str(actual_subject_id) == str(claimed_identity_id))


def gallery_positive_scores(model, pair_matrix: np.ndarray) -> np.ndarray:
    """Score pair rows with repository semantics, using BLAS for binary RBF SVC.

    For a fitted StandardScaler + binary SVC pipeline, this computes the same
    RBF decision function from the saved support vectors/dual coefficients, then
    applies the repository's monotonic sigmoid. Other estimators use the existing
    `_positive_scores` implementation unchanged.
    """
    try:
        scaler = model.named_steps["standardscaler"]
        svc = model.named_steps["svc"]
        transformed = scaler.transform(pair_matrix)
        kernel = rbf_kernel(transformed, svc.support_vectors_, gamma=svc._gamma)
        decision = kernel @ svc.dual_coef_[0] + svc.intercept_[0]
        return np.asarray(expit(decision), dtype=np.float64)
    except (AttributeError, KeyError, TypeError):
        from .verification import _positive_scores
        return np.asarray(_positive_scores(model, pair_matrix), dtype=np.float64)


def split_lfw_identities(successful_by_identity: dict[str, list[int]], seed: int = 20261108) -> dict:
    """Split >=6-image identities 60/20/20; add remaining 2..5-image IDs to training."""
    eligible = sorted(k for k, values in successful_by_identity.items()
                      if len(values) >= MIN_GALLERY_IMAGES)
    if not eligible:
        return {"seed": int(seed), "train": [], "validation": [], "test": [],
                "eligible_gallery_identities": [], "additional_train_identities": [],
                "exploratory": True, "activation_prohibited": True}
    rng = np.random.default_rng(seed)
    order = list(eligible)
    rng.shuffle(order)
    n = len(order)
    if n >= 5:
        n_val = max(1, round(n * .20))
        n_test = max(1, round(n * .20))
        while n_val + n_test >= n:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
    else:
        n_val = 1 if n >= 3 else 0
        n_test = 1 if n >= 2 else 0
    n_train = n - n_val - n_test
    train = order[:n_train]
    validation = order[n_train:n_train + n_val]
    test = order[n_train + n_val:]
    gallery_assigned = set(order)
    additional = sorted(k for k, values in successful_by_identity.items()
                        if 2 <= len(values) < MIN_GALLERY_IMAGES and k not in gallery_assigned)
    train.extend(additional)
    exploratory = len(validation) < MIN_CALIBRATION_IDENTITIES or len(test) < MIN_CALIBRATION_IDENTITIES
    all_sets = [set(train), set(validation), set(test)]
    if any(all_sets[i] & all_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise AssertionError("Identity leakage detected in LFW split.")
    return {
        "seed": int(seed), "train": sorted(train), "validation": sorted(validation),
        "test": sorted(test), "eligible_gallery_identities": sorted(eligible),
        "additional_train_identities": additional, "exploratory": exploratory,
        "activation_prohibited": exploratory,
        "gallery_split_rule": "shuffle eligible identities; 60% train, 20% validation, 20% test",
    }


def allocate_gallery_samples(successful_by_identity: dict[str, list[int]], split_ids: list[str],
                             seed: int) -> dict:
    rng = np.random.default_rng(seed)
    allocations = {}
    for identity in sorted(split_ids):
        candidates = list(successful_by_identity.get(identity, []))
        if len(candidates) < GALLERY_REFERENCES + GALLERY_PROBES:
            raise ValueError(f"{identity} has fewer than 3 references plus 3 probes.")
        shuffled = np.asarray(candidates, dtype=np.int64)
        rng.shuffle(shuffled)
        refs = [int(x) for x in shuffled[:GALLERY_REFERENCES]]
        probes = [int(x) for x in shuffled[GALLERY_REFERENCES:GALLERY_REFERENCES + GALLERY_PROBES]]
        if set(refs) & set(probes):
            raise AssertionError("Reference/probe overlap.")
        allocations[identity] = {"reference_indices": refs, "probe_indices": probes}
    return allocations


def balanced_training_pairs(by_identity: dict[str, list[int]], cap_per_class: int = 2500,
                            seed: int = 20261109) -> tuple[list[tuple[int, int, int]], dict]:
    """Create balanced sample-index pairs without materializing the full impostor pool."""
    rng = random.Random(seed)
    identities = sorted(k for k, v in by_identity.items() if len(v) >= 2)
    rng.shuffle(identities)
    capacities = {k: len(by_identity[k]) * (len(by_identity[k]) - 1) // 2 for k in identities}
    genuine_total = sum(capacities.values())
    genuine_target = min(cap_per_class, genuine_total)
    quotas = {k: min(capacities[k], genuine_target // max(len(identities), 1)) for k in identities}
    remaining = genuine_target - sum(quotas.values())
    while remaining:
        progressed = False
        for identity in identities:
            if quotas[identity] < capacities[identity]:
                quotas[identity] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    pairs: list[tuple[int, int, int]] = []
    per_id_counts = {}
    for identity in identities:
        values = list(map(int, by_identity[identity]))
        target = quotas[identity]
        if target == capacities[identity]:
            chosen = list(itertools.combinations(values, 2))
        else:
            seen = set()
            while len(seen) < target:
                a, b = rng.sample(values, 2)
                seen.add(tuple(sorted((a, b))))
            chosen = sorted(seen)
        pairs.extend((a, b, 1) for a, b in chosen)
        if target:
            per_id_counts[identity] = int(target)
    genuine_ids = sorted(k for k, v in by_identity.items() if len(v) >= 1)
    if len(genuine_ids) < 2:
        return pairs, {"genuine_available": genuine_total, "genuine_used": len(pairs),
                       "impostor_available": 0, "impostor_used": 0,
                       "genuine_pairs_by_identity": per_id_counts}
    impostor_target = min(genuine_target, cap_per_class)
    used = set()
    attempts = 0
    max_attempts = max(10000, impostor_target * 80)
    while len(used) < impostor_target and attempts < max_attempts:
        attempts += 1
        left, right = rng.sample(genuine_ids, 2)
        a, b = rng.choice(by_identity[left]), rng.choice(by_identity[right])
        key = tuple(sorted((int(a), int(b))))
        used.add(key)
    pairs.extend((a, b, 0) for a, b in sorted(used))
    return pairs, {
        "genuine_available": int(genuine_total), "genuine_used": int(sum(v for v in per_id_counts.values())),
        "impostor_available": "not_enumerated", "impostor_used": int(len(used)),
        "genuine_pairs_by_identity": per_id_counts, "sampling_seed": int(seed),
        "identity_pairing": "uniform identity-pair sampling, then uniform sample selection; unique sample pairs",
    }


def quality_scalar(quality: dict) -> float:
    brightness = float(quality.get("brightness_mean", 128.0))
    contrast = float(quality.get("contrast_std", 48.0))
    blur = max(0.0, float(quality.get("blur_laplacian_variance", 0.0)))
    fw = float(quality.get("width", 128))
    fh = float(quality.get("height", 128))
    source_area = max(1.0, float(quality.get("source_width", fw)) * float(quality.get("source_height", fh)))
    crop_area = min(1.0, fw * fh / source_area)
    sharp_score = min(1.0, np.log1p(blur) / np.log1p(500.0))
    contrast_score = min(1.0, max(0.0, contrast / 65.0))
    crop_score = min(1.0, crop_area / .25)
    lighting_penalty = min(1.0, max(0.0, (52 - brightness) / 52, (brightness - 205) / 50))
    return float(np.clip(.4 * sharp_score + .3 * contrast_score + .3 * crop_score - .25 * lighting_penalty, 0, 1))


def minimum_quality_failure(quality: dict) -> bool:
    warnings = quality.get("warnings") or []
    warning_names = set()
    for item in warnings:
        if isinstance(item, dict):
            warning_names.add(str(item.get("code", "")).lower())
            continue
        # The existing improved_v2 extractor currently emits human-readable
        # warning strings rather than codes. Normalize both forms here.
        text = str(item).lower()
        if "sharpness" in text or "blur" in text:
            warning_names.add("blur")
        if "brightness" in text or "lighting" in text:
            warning_names.add("brightness")
        if "contrast" in text:
            warning_names.add("contrast")
        if "small image area" in text or "crop area" in text:
            warning_names.add("crop_area")
    return bool(warning_names & {"blur", "brightness", "contrast", "crop_area"})


def fit_quality_boundaries(validation_qualities: list[dict]) -> dict:
    scores = np.asarray([quality_scalar(q) for q in validation_qualities], dtype=np.float64)
    if not len(scores):
        return {"method": "validation_score_tertiles", "boundaries": None}
    low, high = np.quantile(scores, [1 / 3, 2 / 3]).tolist()
    return {"method": "validation_score_tertiles", "formula": "0.4*sharpness + 0.3*contrast + 0.3*crop - 0.25*lighting penalty",
            "boundaries": {"poor_below": float(low), "acceptable_below": float(high)}}


def fit_quality_thresholds(validation_trials: list[dict], global_threshold: float,
                           min_genuine=50, min_impostor=500, min_subjects=15) -> dict:
    # Use one genuine row per query to avoid overweighting images repeated as impostor claims.
    probe_quality = {}
    for row in validation_trials:
        if row.get("label") == 1:
            probe_quality.setdefault(row.get("query_sample_id"), row.get("quality", {}))
    boundaries = fit_quality_boundaries(list(probe_quality.values()))
    categories = {}
    for category in ("GOOD", "ACCEPTABLE", "POOR"):
        subset = [r for r in validation_trials if quality_category(r.get("quality", {}), boundaries) == category]
        genuine = sum(int(r["label"]) for r in subset)
        impostor = len(subset) - genuine
        subjects = len({r["actual_subject_id"] for r in subset})
        if genuine >= min_genuine and impostor >= min_impostor and subjects >= min_subjects:
            threshold, far, frr, count = _select_thresholds_for_rows(subset)
            if category == "POOR":
                threshold = max(float(global_threshold), float(threshold))
            # Report rates at the threshold that is actually stored and applied,
            # including the POOR-category global-threshold floor.
            applied = binary_rates([r["label"] for r in subset], [r["score"] for r in subset], threshold)
            far, frr = applied["far"], applied["frr"]
            categories[category] = {"threshold": float(threshold), "fallback": False,
                "validation_genuine": genuine, "validation_impostor": impostor,
                "actual_subjects": subjects, "far": float(far), "frr": float(frr),
                "candidate_threshold_count": int(count)}
        else:
            categories[category] = {"threshold": float(global_threshold), "fallback": True,
                "reason": "minimum category validation evidence not met", "validation_genuine": genuine,
                "validation_impostor": impostor, "actual_subjects": subjects}
    return {"quality_boundaries": boundaries, "categories": categories,
        "poor_quality_never_uses_lower_threshold": True,
        "hard_warning_action": "RECAPTURE_REQUIRED"}


def _select_thresholds_for_rows(rows):
    from .verification import _select_threshold
    labels = np.asarray([r["label"] for r in rows], dtype=np.int8)
    scores = np.asarray([r["score"] for r in rows], dtype=np.float64)
    threshold, far, frr, count = _select_threshold(labels, scores)
    return float(threshold), float(far), float(frr), int(count)


def quality_category(quality: dict, boundaries: dict) -> str:
    b = boundaries.get("boundaries")
    if not b:
        return "GLOBAL_FALLBACK"
    score = quality_scalar(quality)
    return "POOR" if score < b["poor_below"] else "ACCEPTABLE" if score < b["acceptable_below"] else "GOOD"


def _candidates(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    vals = np.unique(scores)
    return np.unique(np.concatenate(([np.nextafter(vals[0], -np.inf)],
        (vals[:-1] + vals[1:]) / 2 if len(vals) > 1 else np.empty(0),
        vals, [np.nextafter(vals[-1], np.inf)])) if len(vals) else np.asarray([], dtype=float))


def binary_rates(labels, scores, threshold) -> dict:
    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= float(threshold)).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    far = fp / (fp + tn) if fp + tn else 0.0
    frr = fn / (fn + tp) if fn + tp else 0.0
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    return {"far": float(far), "frr": float(frr), "hter": float((far + frr) / 2),
            "accuracy": float(accuracy), "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "genuine_trials": int(tp + fn), "impostor_trials": int(fp + tn)}


def score_summary(labels, scores, *, actual_subjects=None, claimed_subjects=None) -> dict:
    from .verification import _curve
    y = np.asarray(labels, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2 or not np.isfinite(s).all():
        raise ValueError("Metrics require finite genuine and impostor gallery scores.")
    curve = _curve(y, s)
    candidates = _candidates(y, s)
    scored = [(binary_rates(y, s, t), float(t)) for t in candidates]
    balanced, threshold = min(scored, key=lambda it: (it[0]["hter"], it[0]["far"], -it[1]))
    conservative_candidates = [(m, t) for m, t in scored if m["far"] <= .01]
    conservative, conservative_threshold = min(conservative_candidates,
        key=lambda it: (it[0]["frr"], it[0]["far"], it[1])) if conservative_candidates else (None, None)
    auc = float(roc_auc_score(y, s))
    hist_g, edges = np.histogram(s[y == 1], bins=30, range=(0, 1), density=False)
    hist_i, _ = np.histogram(s[y == 0], bins=edges, density=False)
    overlap = float(np.minimum(hist_g / max(1, int((y == 1).sum())),
                               hist_i / max(1, int((y == 0).sum()))).sum())
    out = {"auc": auc, "eer": curve["eer"], "eer_threshold": curve["eer_threshold"],
           "roc": curve["roc"], "balanced_threshold": threshold, "balanced": balanced,
           "conservative_threshold": conservative_threshold, "conservative": conservative,
           "conservative_far_target_supported": bool((y == 0).sum() >= 300 and
               len(set(actual_subjects or [])) >= 30 and len(set(claimed_subjects or [])) >= 30),
           "candidate_threshold_count": int(len(candidates)), "unique_score_count": int(len(np.unique(s))),
           "score_min": float(s.min()), "score_max": float(s.max()), "score_std": float(s.std()),
           "histogram": {"edges": edges.tolist(), "genuine": hist_g.tolist(), "impostor": hist_i.tolist()},
           "distribution_overlap_estimate": overlap}
    return out


def group_bootstrap_ci(trials: list[dict], threshold: float, seed=20261110, reps=500) -> dict:
    """Participant-cluster percentile intervals; resample actual identities, not pairs."""
    groups = {}
    for row in trials:
        groups.setdefault(row["actual_subject_id"], []).append(row)
    ids = sorted(groups)
    if len(ids) < 2:
        return {"method": "participant_cluster_bootstrap", "groups": len(ids), "intervals": None}
    rng = np.random.default_rng(seed)
    values = {k: [] for k in ("accuracy", "far", "frr")}
    for _ in range(reps):
        chosen = rng.choice(ids, size=len(ids), replace=True)
        rows = [r for group in chosen for r in groups[str(group)]]
        y = [r["label"] for r in rows]
        s = [r["score"] for r in rows]
        if len(set(y)) < 2:
            continue
        metrics = binary_rates(y, s, threshold)
        for key in values:
            values[key].append(metrics[key])
    return {"method": "participant_cluster_bootstrap_percentile", "seed": seed, "replicates": reps,
            "groups": len(ids), "intervals": {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
                for k, v in values.items() if v}}

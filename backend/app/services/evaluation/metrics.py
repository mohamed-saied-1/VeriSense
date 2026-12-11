"""Verification metrics. Convention: label 1 = genuine (positive), 0 = impostor (negative); accept iff score >= threshold.

TP genuine accepted | FN genuine rejected | FP impostor accepted | TN impostor rejected
FAR = FP/(FP+TN)    | FRR = FN/(FN+TP)
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


class MetricError(ValueError):
    pass


def _prep(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape or y.ndim != 1:
        raise MetricError("labels and scores must be 1-D arrays of equal length")
    if y.all() or (~y).all():
        raise MetricError("both genuine and impostor trials are required")
    return y, s


def confusion_counts(labels, predictions) -> dict[str, int]:
    y, p = np.asarray(labels).astype(bool), np.asarray(predictions).astype(bool)
    return {"tp": int((y & p).sum()), "fn": int((y & ~p).sum()), "fp": int((~y & p).sum()), "tn": int((~y & ~p).sum())}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95 % Wilson score interval for a proportion k/n (important for small trial counts)."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def verification_metrics(labels, scores, threshold: float) -> dict:
    y, s = _prep(labels, scores)
    c = confusion_counts(y, s >= threshold)
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    n = tp + fn + fp + tn
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0
    far, frr = _ratio(fp, fp + tn), _ratio(fn, fn + tp)
    return {
        "threshold": float(threshold),
        "confusion_matrix": c,
        "n_genuine": tp + fn, "n_impostor": fp + tn,
        "accuracy": (tp + tn) / n,
        "balanced_accuracy": ((recall or 0.0) + (1 - (far or 0.0))) / 2,
        "precision": precision, "recall": recall, "f1": f1,
        "far": far, "frr": frr,
        "far_ci95": wilson_interval(fp, fp + tn), "frr_ci95": wilson_interval(fn, fn + tp),
    }


def far_frr_curve(labels, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FAR and FRR at every candidate threshold (each distinct score, plus one above the maximum)."""
    y, s = _prep(labels, scores)
    gen, imp = np.sort(s[y]), np.sort(s[~y])
    thr = np.unique(np.concatenate([s, [s.max() + 1e-9]]))
    far = 1.0 - np.searchsorted(imp, thr, side="left") / len(imp)
    frr = np.searchsorted(gen, thr, side="left") / len(gen)
    return thr, far, frr


def compute_eer(labels, scores) -> tuple[float, float]:
    """Equal Error Rate and the threshold where |FAR-FRR| is smallest. EER = (FAR+FRR)/2 at that point."""
    thr, far, frr = far_frr_curve(labels, scores)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thr[i])


def roc_data(labels, scores) -> dict:
    y, s = _prep(labels, scores)
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    thr = np.where(np.isfinite(thr), thr, s.max() + 1e-9)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thr.tolist(), "auc": float(roc_auc_score(y, s))}

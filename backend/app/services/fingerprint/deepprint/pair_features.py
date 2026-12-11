"""Deployment pair representation used by DeepPrint verification candidates."""
from __future__ import annotations

import numpy as np


def build_pair_features(template: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """Return abs-difference, product and cosine features (2D+1 values).

    The descriptor dimension is inferred from the verified encoder output; it
    is deliberately not assumed to be 512 here.
    """
    left = np.asarray(template, dtype=np.float32).reshape(-1)
    right = np.asarray(probe, dtype=np.float32).reshape(-1)
    if left.size == 0 or left.shape != right.shape:
        raise ValueError("Embedding vectors must be non-empty and have equal dimensions.")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Embedding vectors must contain only finite values.")
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    cosine = float(np.dot(left, right) / denom) if denom > 0 else 0.0
    return np.concatenate((np.abs(left - right), left * right, np.asarray([cosine], dtype=np.float32)))

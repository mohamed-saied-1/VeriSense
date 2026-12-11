"""Four-impression template aggregation candidates for validation experiments."""
from __future__ import annotations

import numpy as np

STRATEGIES = ("mean", "normalized_mean", "medoid")


def aggregate_references(references: np.ndarray, strategy: str) -> np.ndarray:
    """Aggregate exactly four finite, dimension-compatible embeddings.

    This exposes protocol choices for offline validation. No strategy is
    selected for production until real validation data supports that choice.
    """
    values = np.asarray(references, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != 4 or values.shape[1] == 0:
        raise ValueError("Exactly four non-empty reference embeddings are required.")
    if not np.isfinite(values).all():
        raise ValueError("Reference embeddings must contain only finite values.")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported template strategy: {strategy}")
    if strategy in ("mean", "normalized_mean"):
        result = values.mean(axis=0, dtype=np.float64).astype(np.float32)
        if strategy == "normalized_mean":
            norm = float(np.linalg.norm(result))
            if norm == 0:
                raise ValueError("Cannot normalize a zero mean template.")
            result /= norm
        return result
    # Medoid: choose the observed embedding with lowest summed cosine distance.
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms == 0):
        raise ValueError("Medoid aggregation requires non-zero reference vectors.")
    normalized = values / norms[:, None]
    distances = 1.0 - normalized @ normalized.T
    return values[int(np.argmin(distances.sum(axis=1)))].copy()

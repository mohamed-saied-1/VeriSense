"""Feature-level (early) fusion: per-block scaling fitted on TRAINING rows only, group-balanced, then concatenation.

Fusion happens BEFORE the classifier sees anything: face-vector and voice-vector are merged into one representation
which feeds a single SVM / Random Forest. (Score averaging would be late fusion and is deliberately not used.)"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.preprocessing import StandardScaler


class MissingModalityError(ValueError):
    pass


class BlockScaler:
    """groups = {"face": ["hog", "lbp"], "voice": ["voice"]}. Each block is z-scored with training statistics, then every
    dimension is multiplied by 1/sqrt(group_dim) so each *modality* carries equal total variance (HOG's 1764 dims must
    not drown out the 44 voice dims)."""

    def __init__(self, groups: dict[str, list[str]]):
        self.groups = groups
        self.blocks = [b for g in groups.values() for b in g]
        self.scalers: dict[str, StandardScaler] = {}
        self.weights: dict[str, float] = {}

    def fit(self, blocks: dict[str, np.ndarray]) -> "BlockScaler":
        self._check(blocks)
        for g, names in self.groups.items():
            dim = sum(blocks[n].shape[1] for n in names)
            for n in names:
                self.scalers[n] = StandardScaler().fit(blocks[n])
                self.weights[n] = 1.0 / np.sqrt(dim)
        return self

    def transform(self, blocks: dict[str, np.ndarray]) -> np.ndarray:
        if not self.scalers:
            raise RuntimeError("BlockScaler is not fitted")
        self._check(blocks)
        return np.hstack([self.scalers[n].transform(blocks[n]) * self.weights[n] for n in self.blocks]).astype(np.float64)

    def _check(self, blocks: dict[str, np.ndarray]) -> None:
        missing = [b for b in self.blocks if b not in blocks]
        if missing:
            raise MissingModalityError(f"missing feature blocks: {missing}")


@dataclass
class AlignedTable:
    """Rows where every requested modality exists for the same (user, session). `index[m][r]` is the row in modality m's
    own table that supplies modality m for aligned row r."""
    users: np.ndarray
    sessions: np.ndarray
    index: dict[str, np.ndarray]
    skipped: list[dict] = field(default_factory=list)


def align_modalities(tables: dict[str, dict]) -> AlignedTable:
    """tables[m] = {"users": array, "sessions": array}. Within each (user, session), the k-th capture of every modality is
    paired with the k-th capture of the others (k < min count). Groups missing a modality are skipped and reported,
    never filled with fabricated features."""
    mods = list(tables)
    keys = [set(zip(map(str, tables[m]["users"]), map(str, tables[m]["sessions"]))) for m in mods]
    all_keys = set.union(*keys)
    users, sessions, idx = [], [], {m: [] for m in mods}
    skipped = []
    for key in sorted(all_keys):
        present = {m: np.nonzero((tables[m]["users"].astype(str) == key[0]) & (tables[m]["sessions"].astype(str) == key[1]))[0] for m in mods}
        absent = [m for m in mods if len(present[m]) == 0]
        if absent:
            skipped.append({"user": key[0], "session": key[1], "missing": absent})
            continue
        for k in range(min(len(v) for v in present.values())):
            users.append(key[0]); sessions.append(key[1])
            for m in mods:
                idx[m].append(int(present[m][k]))
    return AlignedTable(np.array(users), np.array(sessions), {m: np.array(v, dtype=int) for m, v in idx.items()}, skipped)

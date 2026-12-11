"""Minutiae extraction (crossing number) and alignment-tolerant minutiae matching."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .preprocess import FingerprintStages

BORDER = 14          # px ignored near the segmentation border
MIN_SEPARATION = 7   # px; closer minutiae are treated as spurious skeleton artefacts
MAX_MINUTIAE = 60

# columns: x, y, orientation (radians mod pi), type (1=ending, 3=bifurcation), local coherence
Minutiae = np.ndarray


def extract_minutiae(st: FingerprintStages) -> Minutiae:
    skel = st.skeleton.astype(np.uint8)
    inner = cv2.erode(st.mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BORDER + 1,) * 2)).astype(bool)
    p = np.pad(skel, 1)
    # 8-neighbourhood in cyclic order
    nb = [p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2], p[1:-1, 0:-2], p[0:-2, 0:-2]]
    cn = sum(np.abs(nb[i].astype(int) - nb[(i + 1) % 8].astype(int)) for i in range(8)) // 2
    ys, xs = np.nonzero((skel == 1) & inner & ((cn == 1) | (cn == 3)))
    pts = [(x, y, st.orientation[y, x], float(cn[y, x]), st.coherence[y, x]) for x, y in zip(xs, ys)]
    pts.sort(key=lambda r: -r[4])                            # most reliable first
    kept: list[tuple] = []
    for r in pts:                                            # greedy spurious-pair suppression
        if all(np.hypot(r[0] - k[0], r[1] - k[1]) >= MIN_SEPARATION for k in kept):
            kept.append(r)
        if len(kept) >= MAX_MINUTIAE:
            break
    return np.array(kept, dtype=np.float32).reshape(-1, 5)


@dataclass
class MatchResult:
    matched: int
    score: float            # matched^2 / (n_a * n_b)
    ratio: float            # matched / min(n_a, n_b)
    rotation_deg: float
    translation_px: tuple[float, float]

    def to_dict(self) -> dict:
        return {"matched_minutiae": self.matched, "match_score": round(self.score, 4), "match_ratio": round(self.ratio, 4),
                "rotation_deg": round(self.rotation_deg, 1), "translation_px": [round(v, 1) for v in self.translation_px]}


def match_minutiae(a: Minutiae, b: Minutiae, dist_tol: float = 12.0, angle_tol_deg: float = 18.0,
                   max_rotation_deg: float = 60.0) -> MatchResult:
    """Anchor-pair alignment search: every (a_i, b_j) proposes a rotation+translation; best one-to-one match count wins.
    Handles rotation and translation between scans (the thing raw pixel comparison cannot)."""
    if len(a) < 3 or len(b) < 3:
        return MatchResult(0, 0.0, 0.0, 0.0, (0.0, 0.0))
    ang_tol = np.deg2rad(angle_tol_deg)
    best = (0, 0.0, (0.0, 0.0))
    pa, pb = a[:, :2], b[:, :2]
    for i in range(len(a)):
        for j in range(len(b)):
            d = np.mod(b[j, 2] - a[i, 2] + np.pi / 2, np.pi) - np.pi / 2       # orientation delta in [-pi/2, pi/2)
            if abs(np.rad2deg(d)) > max_rotation_deg:
                continue
            c, s = np.cos(d), np.sin(d)
            rel = pa - pa[i]
            tx = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], axis=1) + pb[j]
            dist = cdist(tx, pb)
            adiff = np.abs(np.mod(a[:, 2, None] + d - b[None, :, 2] + np.pi / 2, np.pi) - np.pi / 2)
            ok = (dist <= dist_tol) & (adiff <= ang_tol)
            if ok.sum() <= best[0]:
                continue
            cost = np.where(ok, dist, np.inf)               # greedy one-to-one assignment
            used_a, used_b, n = set(), set(), 0
            for flat in np.argsort(cost, axis=None):
                ia, ib = divmod(int(flat), cost.shape[1])
                if not np.isfinite(cost[ia, ib]):
                    break
                if ia in used_a or ib in used_b:
                    continue
                used_a.add(ia); used_b.add(ib); n += 1
            if n > best[0]:
                best = (n, float(np.rad2deg(d)), (float(pb[j, 0] - pa[i, 0]), float(pb[j, 1] - pa[i, 1])))
    n, rot, trans = best
    return MatchResult(n, n * n / (len(a) * len(b)), n / min(len(a), len(b)), rot, trans)

"""Explainable, rotation/translation-tolerant fingerprint descriptor built from ridge and minutiae statistics."""
from __future__ import annotations

import numpy as np

from .minutiae import MAX_MINUTIAE, Minutiae, extract_minutiae
from .preprocess import FingerprintQuality, FingerprintStages

N_ORI, N_RING, N_RAD, N_NN, N_PAIR = 16, 4, 6, 6, 8
FP_DIM = N_ORI + 2 + N_RING + 4 + N_RAD + N_NN + N_PAIR + 1   # 47

MIN_FOREGROUND, MIN_COHERENCE, MIN_MINUTIAE = 0.25, 0.20, 8


def assess_quality(st: FingerprintStages, minutiae: Minutiae) -> FingerprintQuality:
    fg = float(st.mask.mean())
    coh = float(st.coherence[st.mask].mean()) if st.mask.any() else 0.0
    reasons = []
    if fg < MIN_FOREGROUND:
        reasons.append("fingerprint_area_too_small")
    if coh < MIN_COHERENCE:
        reasons.append("ridge_pattern_unclear")
    if len(minutiae) < MIN_MINUTIAE:
        reasons.append("too_few_minutiae")
    return FingerprintQuality(not reasons, fg, coh, len(minutiae), reasons)


def extract_fingerprint_features(st: FingerprintStages, minutiae: Minutiae | None = None) -> np.ndarray:
    """47-d vector. Orientation histogram is circularly shifted to its dominant bin (rotation tolerance);
    all spatial statistics are measured relative to the foreground centroid (translation tolerance)."""
    if minutiae is None:
        minutiae = extract_minutiae(st)
    mask = st.mask
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros(FP_DIM, dtype=np.float32)
    cx, cy = xs.mean(), ys.mean()
    radius = max(np.sqrt(mask.sum() / np.pi), 1.0)

    w = st.coherence[mask]
    hist, _ = np.histogram(st.orientation[mask], bins=N_ORI, range=(0, np.pi), weights=w)
    hist = hist / max(hist.sum(), 1e-6)
    ori = np.roll(hist, -int(np.argmax(hist)))

    dens_map = st.skeleton.astype(np.float32)
    rr = np.hypot(ys - cy, xs - cx) / radius
    ring_edges = np.linspace(0, 1.0, N_RING + 1)
    rings = [dens_map[ys, xs][(rr >= lo) & (rr < hi)].mean() if ((rr >= lo) & (rr < hi)).any() else 0.0
             for lo, hi in zip(ring_edges[:-1], ring_edges[1:])]
    density = [dens_map[mask].mean(), dens_map[mask].std()]

    n = len(minutiae)
    n_end = int((minutiae[:, 3] == 1).sum()) if n else 0
    n_bif = n - n_end
    counts = [n / MAX_MINUTIAE, n_end / MAX_MINUTIAE, n_bif / MAX_MINUTIAE, (n_end / n) if n else 0.0]

    if n:
        dist_c = np.hypot(minutiae[:, 0] - cx, minutiae[:, 1] - cy) / radius
        radial, _ = np.histogram(dist_c, bins=N_RAD, range=(0, 1.2))
        radial = radial / n
    else:
        radial = np.zeros(N_RAD)
    if n >= 2:
        d = np.hypot(*(minutiae[:, None, :2] - minutiae[None, :, :2]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        nn, _ = np.histogram(d.min(axis=1) / radius, bins=N_NN, range=(0, 0.3))
        nn = nn / n
        iu = np.triu_indices(n, 1)
        pair, _ = np.histogram(d[iu] / radius, bins=N_PAIR, range=(0, 2.0))
        pair = pair / max(len(iu[0]), 1)
    else:
        nn, pair = np.zeros(N_NN), np.zeros(N_PAIR)

    vec = np.concatenate([ori, density, rings, counts, radial, nn, pair, [float(w.mean())]])
    assert vec.shape[0] == FP_DIM
    return vec.astype(np.float32)

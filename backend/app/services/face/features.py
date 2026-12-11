"""Traditional face descriptors: HOG (edge/structure) and LBP (texture)."""
from __future__ import annotations

import numpy as np
from skimage.feature import hog, local_binary_pattern

from .preprocess import FACE_SIZE

HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")
LBP_P, LBP_R, LBP_GRID = 8, 1, 8          # uniform LBP -> P+2 = 10 bins, 8x8 spatial grid
LBP_BINS = LBP_P + 2

_cells = FACE_SIZE // HOG_PARAMS["pixels_per_cell"][0]
HOG_DIM = (_cells - 1) ** 2 * 4 * HOG_PARAMS["orientations"]   # 1764
LBP_DIM = LBP_GRID * LBP_GRID * LBP_BINS                        # 640
FACE_FEATURE_MODES = {"hog": HOG_DIM, "lbp": LBP_DIM, "hog_lbp": HOG_DIM + LBP_DIM}


def extract_hog(face_u8: np.ndarray) -> np.ndarray:
    _check(face_u8)
    return hog(face_u8, **HOG_PARAMS).astype(np.float32)


def extract_lbp(face_u8: np.ndarray) -> np.ndarray:
    """Per-cell uniform-LBP histograms (L1-normalised) concatenated over an 8x8 grid."""
    _check(face_u8)
    codes = local_binary_pattern(face_u8, LBP_P, LBP_R, method="uniform")
    step = FACE_SIZE // LBP_GRID
    hists = []
    for i in range(LBP_GRID):
        for j in range(LBP_GRID):
            cell = codes[i * step : (i + 1) * step, j * step : (j + 1) * step]
            h, _ = np.histogram(cell, bins=LBP_BINS, range=(0, LBP_BINS))
            hists.append(h / max(h.sum(), 1))
    return np.concatenate(hists).astype(np.float32)


def extract_face_features(face_u8: np.ndarray, mode: str = "hog_lbp") -> np.ndarray:
    if mode not in FACE_FEATURE_MODES:
        raise ValueError(f"mode must be one of {sorted(FACE_FEATURE_MODES)}")
    parts = []
    if "hog" in mode:
        parts.append(extract_hog(face_u8))
    if "lbp" in mode:
        parts.append(extract_lbp(face_u8))
    return np.concatenate(parts)


def _check(face_u8: np.ndarray) -> None:
    if face_u8.shape != (FACE_SIZE, FACE_SIZE) or face_u8.dtype != np.uint8:
        raise ValueError(f"expected uint8 {FACE_SIZE}x{FACE_SIZE} grayscale face, got {face_u8.shape} {face_u8.dtype}")

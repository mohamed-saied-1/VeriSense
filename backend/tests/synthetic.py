"""Synthetic fixtures for PLUMBING TESTS ONLY. Never used to report biometric accuracy."""
from __future__ import annotations

import cv2
import numpy as np


def synthetic_fingerprint(identity: int, size: int = 256, angle_deg: float = 0.0, shift: tuple[int, int] = (0, 0),
                          noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """Ridge pattern: warped concentric ridges whose warp field depends on `identity`.
    Different identities have different warp fields -> different minutiae layouts."""
    rid = np.random.default_rng(1000 + identity)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size / 2, size / 2
    x, y = xx - cx, yy - cy
    ph = rid.uniform(0, 2 * np.pi, 3)
    r = np.sqrt((x / 1.0) ** 2 + (y / 1.3) ** 2)
    th = np.arctan2(y, x)
    warp = 6 * np.sin(2 * th + ph[0]) + 4 * np.sin(3 * th + ph[1]) + 5 * np.sin(r / 17 + ph[2]) + 0.04 * x * rid.uniform(-1, 1)
    img = 0.5 + 0.5 * np.cos(2 * np.pi * (r + warp) / 9.0)           # dark ridges where cos is low
    # fingertip-shaped foreground
    fg = (((x / (size * 0.42)) ** 2 + (y / (size * 0.47)) ** 2) < 1).astype(np.float32)
    img = img * fg + 0.9 * (1 - fg)
    img = (img * 255).astype(np.uint8)
    m = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    m[:, 2] += shift
    img = cv2.warpAffine(img, m, (size, size), borderValue=230)
    n = np.random.default_rng(seed).normal(0, noise * 255, img.shape)
    return np.clip(img + n, 0, 255).astype(np.uint8)

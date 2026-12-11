"""Traditional fingerprint enhancement: CLAHE -> normalise -> orientation field -> Gabor -> segment -> binarise -> skeleton."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.morphology import skeletonize

FP_SIZE = 256
BLOCK = 16
N_GABOR = 12


class FingerprintDecodeError(ValueError):
    pass


@dataclass
class FingerprintQuality:
    ok: bool
    foreground_ratio: float = 0.0
    mean_coherence: float = 0.0
    n_minutiae: int = 0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class FingerprintStages:
    gray: np.ndarray            # uint8 FP_SIZE^2
    enhanced: np.ndarray        # uint8, CLAHE
    orientation: np.ndarray     # float32 radians in [0, pi): ridge direction
    coherence: np.ndarray       # float32 [0,1]
    gabor: np.ndarray           # float32 Gabor-enhanced (ridges positive)
    mask: np.ndarray            # bool foreground
    binary: np.ndarray          # bool ridges
    skeleton: np.ndarray        # bool 1-px ridges
    ridge_period: float


def decode_fingerprint(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FingerprintDecodeError("File is not a decodable image")
    return img


def estimate_orientation(img: np.ndarray, sigma: float = 7.0) -> tuple[np.ndarray, np.ndarray]:
    """Gradient-based (doubled-angle) orientation field. Returns ridge direction in [0, pi) and coherence."""
    f = img.astype(np.float32)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    gxx, gyy, gxy = gx * gx, gy * gy, gx * gy
    gxx, gyy, gxy = (cv2.GaussianBlur(a, (0, 0), sigma) for a in (gxx, gyy, gxy))
    grad_dir = 0.5 * np.arctan2(2 * gxy, gxx - gyy)           # direction of max gradient (normal to ridge)
    ridge_dir = np.mod(grad_dir + np.pi / 2, np.pi)
    coh = np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2) / (gxx + gyy + 1e-6)
    return ridge_dir.astype(np.float32), np.clip(coh, 0, 1).astype(np.float32)


def estimate_ridge_period(img: np.ndarray, mask: np.ndarray) -> float:
    """Dominant ridge period (pixels) from the radially averaged Fourier spectrum; falls back to 9 px."""
    f = img.astype(np.float32)
    f = (f - cv2.GaussianBlur(f, (0, 0), 6.0)) * mask       # high-pass: remove low-frequency/edge leakage
    win = np.outer(np.hanning(f.shape[0]), np.hanning(f.shape[1])).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(f * win)))
    c = f.shape[0] // 2
    yy, xx = np.indices(mag.shape)
    r = np.hypot(yy - c, xx - c).astype(int)
    prof = np.bincount(r.ravel(), mag.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    lo, hi = int(FP_SIZE / 16), int(FP_SIZE / 4)              # periods 4..16 px
    if hi <= lo or hi >= len(prof):
        return 9.0
    peak = lo + int(np.argmax(prof[lo:hi]))
    return float(np.clip(FP_SIZE / max(peak, 1), 5.0, 14.0))


def gabor_enhance(norm: np.ndarray, orientation: np.ndarray, period: float) -> np.ndarray:
    """Oriented Gabor filtering: filter with N_GABOR orientations, pick per pixel by local ridge orientation."""
    bank = []
    for k in range(N_GABOR):
        normal = k * np.pi / N_GABOR + np.pi / 2             # kernel theta = normal to ridge direction
        kern = cv2.getGaborKernel((21, 21), sigma=period * 0.55, theta=normal, lambd=period, gamma=0.8, psi=0)
        kern -= kern.mean()
        bank.append(cv2.filter2D(norm, cv2.CV_32F, kern))
    bank = np.stack(bank)
    idx = np.round(orientation / (np.pi / N_GABOR)).astype(int) % N_GABOR
    return np.take_along_axis(bank, idx[None], axis=0)[0]


def segment(img: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Block-variance foreground segmentation + morphological clean-up."""
    f = img.astype(np.float32)
    mean = cv2.blur(f, (block, block))
    var = cv2.blur(f * f, (block, block)) - mean * mean
    mask = (var > 0.25 * np.percentile(var, 90)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (block, block))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask.astype(bool)


def preprocess_fingerprint(gray: np.ndarray, ridges_dark: bool = True) -> FingerprintStages:
    gray = cv2.resize(gray, (FP_SIZE, FP_SIZE), interpolation=cv2.INTER_AREA)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    smooth = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    mask = segment(smooth)
    f = smooth.astype(np.float32)
    if mask.any():
        f = (f - f[mask].mean()) / (f[mask].std() + 1e-6)
    if ridges_dark:
        f = -f                                               # make ridges positive
    orient, coh = estimate_orientation(f)
    period = estimate_ridge_period(f, mask)
    gabor = gabor_enhance(f, orient, period)
    binary = (gabor > 0) & mask
    skel = skeletonize(binary)
    return FingerprintStages(gray, enhanced, orient, coh, gabor, mask, binary, skel, period)

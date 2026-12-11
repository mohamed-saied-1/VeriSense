"""Synthetic media builders for API PLUMBING tests (never used to claim accuracy)."""
from __future__ import annotations

import io

import cv2
import numpy as np
import soundfile as sf
from skimage import data

from tests.synthetic import synthetic_fingerprint

SR = 16000


def face_png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.9, 1.12), beta=rng.uniform(-12, 12))
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    m = np.float32([[1, 0, int(rng.integers(-5, 6))], [0, 1, int(rng.integers(-5, 6))]])
    img = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
    return cv2.imencode(".png", img)[1].tobytes()


def _wav(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y.astype("float32"), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def voice_wav(f0: float, seed: int, dur: float = 1.5) -> bytes:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, dur, int(dur * SR), endpoint=False)
    f0 = f0 * rng.uniform(0.98, 1.02)
    s = sum(a * np.sin(2 * np.pi * f0 * k * t) for k, a in ((1, 0.5), (2, 0.25), (3, 0.12))) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    pad = lambda n: 0.004 * rng.standard_normal(int(n * SR))
    return _wav(np.concatenate([pad(0.4), s, pad(0.4)]))


WORDS = {"DASHBOARD": (300, 900), "REPORTS": (900, 300), "HELP": (600, 620), "LOCK": (1400, 1500)}


def word_wav(label: str, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    f_a, f_b = (f * rng.uniform(0.96, 1.04) for f in WORDS[label])
    t = np.linspace(0, 0.6, int(0.6 * SR), endpoint=False)
    f = f_a + (f_b - f_a) * t / t[-1]
    y = 0.6 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.hanning(len(t))
    pad = lambda n: 0.004 * rng.standard_normal(int(n * SR))
    return _wav(np.concatenate([pad(0.3), y, pad(0.3)]))


def fp_png(identity: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = synthetic_fingerprint(identity, angle_deg=float(rng.uniform(-6, 6)), shift=(int(rng.integers(-4, 5)), int(rng.integers(-4, 5))), seed=seed)
    return cv2.imencode(".png", img)[1].tobytes()

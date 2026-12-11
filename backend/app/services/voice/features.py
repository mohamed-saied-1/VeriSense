"""Voice descriptors: MFCC (mean+std), ZCR (mean+std), RMS (mean+std) -> fixed-length vector."""
from __future__ import annotations

import librosa
import numpy as np

from .preprocess import TARGET_SR

N_MFCC = 20
FRAME, HOP, N_FFT, N_MELS = 400, 160, 512, 40      # 25 ms window, 10 ms hop at 16 kHz
VOICE_DIM = N_MFCC * 2 + 2 + 2                      # 44


def extract_voice_features(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    if sr != TARGET_SR:
        raise ValueError(f"expected {TARGET_SR} Hz audio (run preprocess_audio first)")
    if len(y) < FRAME * 2:
        raise ValueError("audio too short for feature extraction")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP, win_length=FRAME, n_mels=N_MELS)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=FRAME, hop_length=HOP)[0]
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    vec = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1),
                          [zcr.mean(), zcr.std(), rms.mean(), rms.std()]])
    return vec.astype(np.float32)

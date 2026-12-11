"""Isolated-word command recognition: MFCC + ZCR + RMS (+ coarse temporal MFCC segments) -> calibrated SVM."""
from __future__ import annotations

import librosa
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..voice import extract_voice_features
from ..voice.features import FRAME, HOP, N_FFT, N_MELS
from ..voice.preprocess import TARGET_SR

DEFAULT_VOCABULARY = ["DASHBOARD", "REPORTS", "HELP", "LOCK"]
MIN_COMMAND_SPEECH_S = 0.25
MIN_CONFIDENCE = 0.5
N_SEGMENTS, N_SEG_MFCC = 4, 13
COMMAND_DIM = 44 + N_SEGMENTS * N_SEG_MFCC


class CommandModelError(RuntimeError):
    pass


def extract_command_features(y: np.ndarray) -> np.ndarray:
    """Global voice statistics (44) + mean MFCCs of 4 consecutive time segments (52): keeps coarse word-shape information
    that plain mean/std summaries throw away."""
    base = extract_voice_features(y, TARGET_SR)
    mfcc = librosa.feature.mfcc(y=y, sr=TARGET_SR, n_mfcc=N_SEG_MFCC, n_fft=N_FFT, hop_length=HOP, win_length=FRAME, n_mels=N_MELS)
    segs = [s.mean(axis=1) for s in np.array_split(mfcc, N_SEGMENTS, axis=1)]
    return np.concatenate([base, *segs]).astype(np.float32)


def train_command_model(X: np.ndarray, labels: np.ndarray, seed: int = 42) -> tuple[object, dict]:
    labels = np.asarray(labels).astype(str)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise CommandModelError("Need recordings of at least two different commands.")
    if counts.min() < 3:
        raise CommandModelError(f"Every command needs at least 3 recordings (smallest has {int(counts.min())}).")
    svc = SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=seed)
    pipe = make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, method="sigmoid", cv=3))
    pipe.fit(X, labels)
    folds = int(min(3, counts.min()))
    cv = cross_val_score(make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced")),
                         X, labels, cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    info = {"vocabulary": classes.tolist(), "samples_per_command": dict(zip(classes.tolist(), counts.tolist())),
            "cv_accuracy": float(cv.mean()), "cv_note": "Stratified k-fold over individual recordings (NOT session-aware): optimistic."}
    return pipe, info


def recognize(pipe, x: np.ndarray, min_confidence: float = MIN_CONFIDENCE) -> dict:
    proba = pipe.predict_proba(x[None, :])[0]
    classes = list(pipe.classes_)
    i = int(np.argmax(proba))
    conf = float(proba[i])
    return {"command": classes[i] if conf >= min_confidence else "UNKNOWN", "best_guess": classes[i], "confidence": conf,
            "scores": {c: float(p) for c, p in zip(classes, proba)}}

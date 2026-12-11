"""Traditional audio preprocessing for voice verification (mono, 16 kHz, trim, validate, normalise)."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16_000
MIN_SPEECH_S = 0.8
MAX_DURATION_S = 20.0
MIN_PEAK = 1e-3
MAX_CLIPPING_RATIO = 0.02
MIN_SNR_DB = 6.0
TRIM_TOP_DB = 30


class AudioDecodeError(ValueError):
    pass


@dataclass
class VoiceQuality:
    ok: bool
    duration_s: float = 0.0
    speech_duration_s: float = 0.0
    silence_ratio: float = 0.0
    clipping_ratio: float = 0.0
    snr_db: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def load_audio(source: bytes | str | Path) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG via soundfile (browser recordings are converted to WAV client-side)."""
    try:
        handle = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
        y, sr = sf.read(handle, dtype="float32", always_2d=False)
    except Exception as exc:  # noqa: BLE001 - soundfile raises several types
        raise AudioDecodeError("Could not decode audio. Upload a WAV/FLAC/OGG file.") from exc
    return y, int(sr)


def preprocess_audio(y: np.ndarray, sr: int, min_speech_s: float = MIN_SPEECH_S) -> tuple[np.ndarray | None, VoiceQuality]:
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.nan_to_num(y.astype(np.float32))
    duration = len(y) / sr if sr else 0.0
    reasons: list[str] = []
    if duration > MAX_DURATION_S:
        return None, VoiceQuality(False, duration, reasons=["recording_too_long"])
    if len(y) == 0 or float(np.max(np.abs(y))) < MIN_PEAK:
        return None, VoiceQuality(False, duration, silence_ratio=1.0, reasons=["recording_is_silent"])

    clipping = float(np.mean(np.abs(y) >= 0.99))
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    y = y - float(np.mean(y))  # remove DC offset

    trimmed, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    speech_s = len(trimmed) / TARGET_SR
    silence_ratio = 1.0 - (len(trimmed) / max(len(y), 1))
    snr = _estimate_snr_db(y)  # untrimmed: leading/trailing pauses give the noise floor

    if speech_s < min_speech_s:
        reasons.append("too_little_speech")
    if clipping > MAX_CLIPPING_RATIO:
        reasons.append("audio_clipping")
    if snr < MIN_SNR_DB:
        reasons.append("too_noisy")
    quality = VoiceQuality(not reasons, duration, speech_s, silence_ratio, clipping, snr, reasons)
    if reasons:
        return None, quality

    peak = float(np.max(np.abs(trimmed)))
    return (trimmed / peak * 0.95).astype(np.float32), quality   # peak normalisation


def _estimate_snr_db(y: np.ndarray) -> float:
    """Coarse SNR proxy: loud-frame RMS (90th pct) over quiet-frame RMS (10th pct). Needs some pauses; it flags noise-dominated recordings, it is not a calibrated SNR."""
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    if len(rms) < 5:
        return 0.0
    hi, lo = np.percentile(rms, 90), max(np.percentile(rms, 10), 1e-6)
    return float(20 * np.log10(max(hi, 1e-6) / lo))

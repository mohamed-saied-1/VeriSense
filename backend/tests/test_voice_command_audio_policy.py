import io

import numpy as np
import pytest
import soundfile as sf

from app.services.voice.package_runtime import prepare_command_audio


def _wav(samples: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _short_voiced_phrase(seconds: float, sample_rate: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    # Synthetic unit fixture only: voiced harmonics under a word-like amplitude envelope.
    envelope = np.where(np.mod(t, 0.1) < 0.065, 1.0, 0.0)
    return (0.35 * envelope * (np.sin(2 * np.pi * 180 * t) + 0.35 * np.sin(2 * np.pi * 360 * t))).astype(np.float32)


def test_command_audio_accepts_short_whisper_valid_clip_without_ecapa_two_second_floor():
    raw = _wav(_short_voiced_phrase(0.5), 16000)
    waveform, quality = prepare_command_audio(raw)
    assert waveform.shape == (8000,)
    assert quality["ok"] is True
    assert 0.25 <= waveform.size / 16000 < 2.0


def test_command_audio_rejects_clip_below_whisper_quarter_second_minimum():
    with pytest.raises(ValueError, match="at least 0.25 seconds"):
        prepare_command_audio(_wav(_short_voiced_phrase(0.2), 16000))


def test_command_audio_rejects_silence_as_no_usable_speech():
    silence = np.zeros(16000, dtype=np.float32)
    with pytest.raises(ValueError, match="No usable speech detected"):
        prepare_command_audio(_wav(silence, 16000))


def test_command_audio_resamples_browser_sample_rate_and_enforces_package_maximum():
    waveform, quality = prepare_command_audio(_wav(_short_voiced_phrase(0.5, 44100), 44100))
    assert waveform.shape == (8000,)
    assert quality["ok"] is True
    with pytest.raises(ValueError, match="no more than 6 seconds"):
        prepare_command_audio(_wav(_short_voiced_phrase(6.2), 16000))


def test_command_audio_empty_and_corrupt_inputs_have_specific_errors():
    with pytest.raises(ValueError, match="recording is empty"):
        prepare_command_audio(b"")
    with pytest.raises(ValueError, match="Could not decode command audio"):
        prepare_command_audio(b"not an audio file")

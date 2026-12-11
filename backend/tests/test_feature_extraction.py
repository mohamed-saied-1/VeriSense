import cv2
import numpy as np
import pytest
from skimage import data

from app.services.face import FACE_FEATURE_MODES, extract_face_features, extract_hog, extract_lbp, preprocess_face
from app.services.face.preprocess import FACE_SIZE, ImageDecodeError, decode_image
from app.services.fingerprint import (FP_DIM, assess_quality, extract_fingerprint_features, extract_minutiae,
                                      preprocess_fingerprint)
from app.services.voice import VOICE_DIM, extract_voice_features, preprocess_audio
from app.services.voice.preprocess import AudioDecodeError, load_audio
from tests.synthetic import synthetic_fingerprint


@pytest.fixture(scope="module")
def face_img():
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)   # bundled test photo, fixture only


def test_haar_detects_face_and_crops_to_fixed_size(face_img):
    r = preprocess_face(face_img)
    assert r.quality.face_found and r.quality.ok
    assert r.face.shape == (FACE_SIZE, FACE_SIZE) and r.face.dtype == np.uint8


def test_no_face_is_reported_not_faked():
    r = preprocess_face(np.full((240, 320, 3), 127, np.uint8))
    assert r.face is None and not r.quality.ok and "no_face_detected" in r.quality.reasons


def test_undecodable_image_raises():
    with pytest.raises(ImageDecodeError):
        decode_image(b"not an image")


@pytest.mark.parametrize("mode", ["hog", "lbp", "hog_lbp"])
def test_face_feature_dimensions(face_img, mode):
    f = extract_face_features(preprocess_face(face_img).face, mode)
    assert f.shape == (FACE_FEATURE_MODES[mode],) and np.isfinite(f).all()


def test_face_features_deterministic_and_lbp_histograms_normalised(face_img):
    face = preprocess_face(face_img).face
    assert np.array_equal(extract_hog(face), extract_hog(face))
    lbp = extract_lbp(face).reshape(64, 10)
    assert np.allclose(lbp.sum(axis=1), 1.0)


def test_face_feature_rejects_wrong_input():
    with pytest.raises(ValueError):
        extract_hog(np.zeros((64, 64), np.uint8))


def _speech(rng, f0=150, dur=1.5, sr=16000):
    t = np.linspace(0, dur, int(dur * sr), endpoint=False)
    s = 0.5 * np.sin(2 * np.pi * f0 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    pad = lambda n: 0.005 * rng.standard_normal(int(n * sr))
    return np.concatenate([pad(0.4), s, pad(0.4)]).astype("float32"), sr


def test_voice_feature_dimension_and_finite():
    y, sr = _speech(np.random.default_rng(0))
    y2, q = preprocess_audio(y, sr)
    assert q.ok
    f = extract_voice_features(y2)
    assert f.shape == (VOICE_DIM,) == (44,) and np.isfinite(f).all()


def test_voice_resamples_stereo_to_16k_mono():
    y, sr = _speech(np.random.default_rng(1), sr=16000)
    stereo = np.stack([y, y], axis=1)
    import librosa
    up = librosa.resample(stereo.T, orig_sr=16000, target_sr=44100).T
    y2, q = preprocess_audio(up, 44100)
    assert q.ok and y2.ndim == 1 and extract_voice_features(y2).shape == (44,)


def test_voice_rejects_silence_noise_and_short_clips():
    rng = np.random.default_rng(2)
    assert "recording_is_silent" in preprocess_audio(np.zeros(32000, "float32"), 16000)[1].reasons
    assert "too_noisy" in preprocess_audio((0.05 * rng.standard_normal(32000)).astype("float32"), 16000)[1].reasons
    y, sr = _speech(rng, dur=0.2)
    assert not preprocess_audio(y, sr)[1].ok
    assert preprocess_audio(np.ones(16000 * 30, "float32") * 0.1, 16000)[0] is None


def test_voice_undecodable_bytes_raise():
    with pytest.raises(AudioDecodeError):
        load_audio(b"garbage")


def test_fingerprint_pipeline_dimensions_and_stages():
    st = preprocess_fingerprint(synthetic_fingerprint(1, seed=1))
    m = extract_minutiae(st)
    f = extract_fingerprint_features(st, m)
    assert f.shape == (FP_DIM,) == (47,) and np.isfinite(f).all()
    assert st.skeleton.sum() > 0 and st.mask.any()
    assert m.shape[1] == 5 and set(np.unique(m[:, 3])) <= {1.0, 3.0}


def test_fingerprint_blank_image_fails_quality():
    st = preprocess_fingerprint(np.full((300, 300), 200, np.uint8))
    q = assess_quality(st, extract_minutiae(st))
    assert not q.ok and q.reasons

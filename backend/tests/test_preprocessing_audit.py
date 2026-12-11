import io
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pytest
import soundfile as sf

from app.features import (
    DEFAULT_PROFILE,
    FEATURE_DIMENSIONS,
    LEGACY_PROFILE,
    _extract_minutiae,
    _face_descriptor,
    early_fusion,
    extract_features,
    face_features,
    fingerprint_features,
    match_minutiae,
    voice_features,
)
from app.dataset_audit import audit_dataset


def _wav(values, rate=16000):
    stream = io.BytesIO()
    sf.write(stream, values, rate, format="WAV", subtype="PCM_16")
    return stream.getvalue()


def _synthetic_fingerprint():
    y, x = np.mgrid[:256, :256]
    ridge = 127 + 85 * np.sin((x * 0.24) + (y * 0.001 * (x - 128)))
    image = np.clip(ridge, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


@pytest.mark.parametrize("extractor", [voice_features, fingerprint_features])
def test_corrupt_modality_bytes_are_rejected(extractor):
    with pytest.raises((ValueError, RuntimeError)):
        extractor(b"definitely not a media file")


def test_preview_rejects_unknown_profile():
    from app.features import preprocessing_preview
    with pytest.raises(ValueError, match="Unsupported voice preview profile"):
        preprocessing_preview("voice", b"bad", "face_lbp_v2")


@pytest.mark.parametrize("extractor,size", [(face_features, 32), (fingerprint_features, 64)])
def test_small_images_are_rejected_before_feature_extraction(extractor, size):
    image = np.full((size, size), 127, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    with pytest.raises(ValueError, match="at least"):
        extractor(encoded.tobytes())


def test_voice_rejects_silence_and_returns_finite_84_dimensional_vector():
    silence = _wav(np.zeros(16000, dtype=np.float32))
    with pytest.raises(ValueError, match="quiet|speech-like"):
        voice_features(silence)
    t = np.arange(32000) / 16000
    speech_like = (0.25 * np.sin(2 * np.pi * 180 * t) *
                   (0.4 + 0.6 * np.sin(2 * np.pi * 3 * t) ** 2)).astype(np.float32)
    vector, quality = voice_features(_wav(speech_like))
    assert vector.shape == (84,)
    assert np.isfinite(vector).all()
    assert quality["feature_blocks"]["delta_mfcc_mean_std"] == 40


def test_fingerprint_descriptor_is_finite_and_fixed_dimension():
    vector, quality = fingerprint_features(_synthetic_fingerprint())
    assert vector.shape == (53,)
    assert np.isfinite(vector).all()
    assert quality["skeletonization"] == "scikit-image skeletonize"


def test_hog_and_lbp_dimensions_and_finite_values():
    # Descriptor sizing is checked independently of Haar face-detection quality.
    image = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
    _, hog_visual = _face_descriptor({"enhanced": image}, "hog")
    hog_vector, _ = _face_descriptor({"enhanced": image}, "hog")
    lbp_vector, _ = _face_descriptor({"enhanced": image}, "lbp")
    combined, _ = _face_descriptor({"enhanced": image}, "combined")
    assert hog_vector.shape == (8100,)
    assert lbp_vector.shape == (10,)
    assert combined.shape == (8110,)
    assert all(np.isfinite(v).all() for v in (hog_vector, lbp_vector, combined))
    assert hog_visual["hog_visualization"].shape == (128, 128)


def test_crossing_number_finds_ridge_ending_and_bifurcation():
    skeleton = np.zeros((48, 48), dtype=bool)
    skeleton[8:22, 12] = True  # ending at y=8
    skeleton[28, 20:36] = True
    skeleton[28:40, 28] = True  # T junction
    mask = np.ones_like(skeleton, dtype=np.uint8) * 255
    orientation = np.zeros((4, 4), dtype=np.float32)
    coherence = np.ones((4, 4), dtype=np.float32)
    points = _extract_minutiae(skeleton, mask, orientation, coherence, 12)
    assert any(p[3] == 1 for p in points)
    assert any(p[3] == 3 for p in points)


def test_minutiae_match_is_rigid_translation_tolerant():
    ref = [(10., 10., 0.2, 1, .9), (25., 20., .7, 3, .8), (40., 12., 1.1, 1, .9)]
    probe = [(x + 7, y - 4, angle, kind, quality) for x, y, angle, kind, quality in ref]
    result = match_minutiae(ref, probe)
    assert result["matches"] == 3
    assert result["score"] == pytest.approx(1.0)


def test_profiles_are_explicit_and_legacy_voice_dimension_is_preserved():
    assert FEATURE_DIMENSIONS["legacy_v1:voice"] == 44
    assert FEATURE_DIMENSIONS["legacy_v1:fingerprint"] == 22
    t = np.arange(24000) / 16000
    raw = _wav((0.2 * np.sin(2 * np.pi * 160 * t)).astype(np.float32))
    improved, _ = extract_features("voice", raw, DEFAULT_PROFILE)
    train_vector, _ = extract_features("voice", raw, DEFAULT_PROFILE)
    probe_vector, _ = extract_features("voice", raw, DEFAULT_PROFILE)
    assert improved.shape == (84,)
    assert np.array_equal(train_vector, probe_vector)
    fused = early_fusion(np.ones(8110, dtype=np.float32), improved)
    assert fused.shape == (8194,)
    assert np.isfinite(fused).all()


def test_model_artifact_profile_controls_shared_inference_extractor(monkeypatch):
    import joblib
    import app.verification as verification
    from app.features import extract_features

    with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
        model_dir = Path(temporary)
        monkeypatch.setattr(verification, "MODEL_DIR", model_dir)
        legacy_path = model_dir / "voice_svm.joblib"
        joblib.dump({"threshold": 0.5}, legacy_path)
        assert verification.feature_profile_for_model("voice", "svm") == LEGACY_PROFILE
        joblib.dump({"threshold": 0.5, "feature_profile": DEFAULT_PROFILE}, legacy_path)
        assert verification.feature_profile_for_model("voice", "svm") == DEFAULT_PROFILE
        t = np.arange(24000) / 16000
        raw = _wav((0.2 * np.sin(2 * np.pi * 160 * t)).astype(np.float32))
        # Both the enrollment and probe call path use extract_features with the
        # artifact-selected profile; a same-source sample must be deterministic.
        profile = verification.feature_profile_for_model("voice", "svm")
        enrolled, _ = extract_features("voice", raw, profile)
        probe, _ = extract_features("voice", raw, profile)
        assert enrolled.shape == probe.shape == (84,)
        assert np.array_equal(enrolled, probe)


def test_dataset_audit_reports_duplicates_corruption_and_missing_modalities():
    with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
        root = Path(temporary) / "samples"
        root.mkdir()
        good = root / "good.wav"
        data = _wav(np.zeros(16000, dtype=np.float32))
        good.write_bytes(data)
        duplicate = root / "duplicate.wav"
        duplicate.write_bytes(data)
        corrupt = root / "corrupt.bin"
        corrupt.write_bytes(b"broken")
        participants = [{"user_id": "p1"}]
        rows = [
            {"sample_id": "a", "user_id": "p1", "modality": "voice", "session_id": "s1", "path": str(good)},
            {"sample_id": "b", "user_id": "p1", "modality": "voice", "session_id": "s2", "path": str(duplicate)},
            {"sample_id": "c", "user_id": "p1", "modality": "face", "session_id": "s1", "path": str(corrupt)},
        ]
        result = audit_dataset(participants, rows, root)
        assert result["read_only"] is True
        assert result["summary"]["duplicate_content_groups"] == 1
        assert result["summary"]["samples_with_extraction_errors"] >= 2
        assert result["missing_modalities"][0]["modalities"] == ["fingerprint"]
        assert result["session_consistency_warnings"]
        assert all(not candidate["auto_deleted"] for candidate in result["outlier_review_candidates"])


def test_dataset_audit_rejects_paths_outside_sample_root():
    with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
        base = Path(temporary)
        root = base / "samples"
        root.mkdir()
        outside = base / "outside.bin"
        outside.write_bytes(b"not read")
        row = {"sample_id": "x", "user_id": "p", "modality": "face", "session_id": "s", "path": str(outside)}
        report = audit_dataset([{"user_id": "p"}], [row], root)
        assert report["samples"][0]["status"] == "invalid_path"

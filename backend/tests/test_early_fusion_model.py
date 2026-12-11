"""Unit/API-contract checks; synthetic vectors here are not biometric results."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from app.services.fusion import early_fusion_service as service


def _load_training_helpers():
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_cremad_early_fusion.py"
    spec = importlib.util.spec_from_file_location("cremad_early_fusion_training_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_pair_dimensions_order_and_fusion_concatenation():
    face_a = np.zeros(service.FACE_DIM, dtype=np.float32)
    face_b = np.ones(service.FACE_DIM, dtype=np.float32)
    voice_a = np.zeros(service.VOICE_DIM, dtype=np.float32); voice_a[0] = 1.0
    voice_b = np.zeros(service.VOICE_DIM, dtype=np.float32); voice_b[1] = 1.0
    face, voice, fused = service.fuse_pair_features(face_a, face_b, voice_a, voice_b)
    assert face.shape == (1, 16_221)
    assert voice.shape == (1, 385)
    assert fused.shape == (1, 16_606)
    assert np.allclose(face[0, :service.FACE_DIM], 1.0)
    assert np.allclose(face[0, service.FACE_DIM:2 * service.FACE_DIM], 0.0)
    assert face[0, -1] == 0.0
    assert np.array_equal(fused, np.concatenate((face, voice), axis=1))


def test_ecapa_four_reference_template_matches_packaged_normalized_mean_policy():
    refs = np.eye(service.VOICE_DIM, dtype=np.float32)[:4]
    actual = service.voice_template(refs)
    expected = np.mean(refs, axis=0)
    expected = expected / np.linalg.norm(expected)
    assert actual.shape == (192,)
    assert np.allclose(actual, expected, atol=1e-7)
    assert np.isclose(np.linalg.norm(actual), 1.0)


def test_invalid_dimensions_and_nonfinite_features_fail_closed():
    with pytest.raises(ValueError, match="finite"):
        service.face_pair_features(np.full(service.FACE_DIM, np.nan), np.zeros(service.FACE_DIM))
    with pytest.raises(ValueError, match="exactly four"):
        service.voice_template(np.zeros((3, service.VOICE_DIM), dtype=np.float32))
    with pytest.raises(ValueError, match="zero or invalid norm"):
        service.voice_pair_features(np.zeros(service.VOICE_DIM), np.ones(service.VOICE_DIM))


def test_training_trials_keep_face_and_voice_probe_on_same_stem_and_separate_references():
    train = _load_training_helpers()
    actors = ["1001", "1002", "1003"]
    actor_stems = {actor: [f"{actor}_clip_{i}" for i in range(5)] for actor in actors}
    refs = {actor: stems[:4] for actor, stems in actor_stems.items()}
    stems = [stem for actor in actors for stem in actor_stems[actor]]
    index = {stem: i for i, stem in enumerate(stems)}
    rng = np.random.default_rng(7)
    face = rng.normal(size=(len(stems), service.FACE_DIM)).astype(np.float32)
    voice = rng.normal(size=(len(stems), service.VOICE_DIM)).astype(np.float32)
    X, labels, records = train._build_trials("train", actors, refs, actor_stems, index,
        face, voice, train_balanced=True)
    assert X.shape == (6, service.FUSED_DIM)
    assert set(labels.tolist()) == {0, 1}
    assert all(record["probe_stem"] not in record["reference_stems"].split("|") for record in records)
    assert all(len(record["reference_stems"].split("|")) == 4 for record in records)
    assert all(record["probe_actor_id"] in actors and record["enrollment_actor_id"] in actors for record in records)


def test_threshold_selection_is_deterministic_and_uses_validation_scores():
    train = _load_training_helpers()
    labels = np.asarray([0, 0, 1, 1])
    scores = np.asarray([-0.8, -0.2, 0.3, 0.9])
    first = train.choose_threshold(labels, scores)
    second = train.choose_threshold(labels, scores)
    assert first == second
    assert first[1]["hter"] == 0.0


def test_trained_package_status_is_research_only_and_hash_verified():
    response = service.status()
    assert response["status"] == "READY"
    assert response["model_ready"] and response["face_extractor_ready"] and response["ecapa_ready"]
    assert response["feature_dimensions"]["fused_pair"] == 16_606
    assert response["threshold"] == pytest.approx(0.26491116067094356)
    assert response["research_mode"] is True
    assert response["production_ready"] is False


def test_early_fusion_api_requires_paired_multipart_inputs_and_reports_status():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    response = client.get("/api/early-fusion/status")
    assert response.status_code == 200
    assert response.json()["production_ready"] is False
    incomplete = client.post("/api/early-fusion/enroll", data={"consent": "true"})
    assert incomplete.status_code == 422

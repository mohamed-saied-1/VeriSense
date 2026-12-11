import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main
import app.model_registry as registry


SOURCE_ARTIFACT = registry.ORL_SOURCE_ARTIFACT
LFW_SOURCE_ARTIFACT = registry.LFW_SOURCE_ARTIFACT


def test_actual_orl_candidate_schema_profile_dimensions_and_threshold():
    before = hashlib.sha256(SOURCE_ARTIFACT.read_bytes()).hexdigest()
    checked = registry.validate_face_artifact(SOURCE_ARTIFACT, before)
    assert checked["feature_profile"] == "improved_v2"
    assert checked["decision_protocol"] == "gallery_mean_v1"
    assert checked["aggregation_method"] == "mean"
    assert checked["feature_dimension"] == 8110
    assert checked["pair_feature_dimension"] == 16221
    assert checked["threshold"] == pytest.approx(0.4753581686720394)
    assert checked["model"].named_steps["standardscaler"].n_features_in_ == 16221
    assert hashlib.sha256(SOURCE_ARTIFACT.read_bytes()).hexdigest() == before


def test_original_lfw_combined_candidate_is_strictly_compatible_and_hash_stable():
    before = hashlib.sha256(LFW_SOURCE_ARTIFACT.read_bytes()).hexdigest()
    checked = registry.validate_face_artifact(LFW_SOURCE_ARTIFACT, before)
    assert checked["feature_profile"] == "improved_v2"
    assert checked["decision_protocol"] == "gallery_mean_v1"
    assert checked["feature_dimension"] == 8110
    assert checked["pair_feature_dimension"] == 16221
    assert checked["threshold"] == pytest.approx(0.5091415136190468)
    assert checked["model"].named_steps["standardscaler"].n_features_in_ == 16221
    assert checked["model"].named_steps["svc"].kernel == "rbf"
    assert hashlib.sha256(LFW_SOURCE_ARTIFACT.read_bytes()).hexdigest() == before


def test_lfw_registration_activation_and_compatible_orl_rollback_are_isolated(tmp_path, monkeypatch):
    data = tmp_path / "data"
    models = data / "models"
    deployment = models / "deployments"
    source_lfw = data / "experiments" / "lfw" / "combined_svm.joblib"
    orl_deployed = deployment / "orl.joblib"
    source_lfw.parent.mkdir(parents=True)
    deployment.mkdir(parents=True)
    shutil.copyfile(LFW_SOURCE_ARTIFACT, source_lfw)
    shutil.copyfile(SOURCE_ARTIFACT, orl_deployed)
    lfw_hash = hashlib.sha256(source_lfw.read_bytes()).hexdigest()
    orl_hash = hashlib.sha256(orl_deployed.read_bytes()).hexdigest()
    catalog = deployment / "face_models.json"
    active_file = models / "active_face_model.json"
    catalog.write_text(json.dumps({"schema_version": 1, "models": {
        registry.ORL_MODEL_ID: {
            "model_id": registry.ORL_MODEL_ID, "model_version": "orl-version",
            "status": "Active", "artifact_path": "models/deployments/orl.joblib",
            "sha256": orl_hash, "feature_profile": "improved_v2",
            "decision_protocol": "gallery_mean_v1", "threshold": 0.4753581686720394,
        }
    }}), encoding="utf-8")
    active_file.write_text(json.dumps({"schema_version": 1,
        "active_face_model_id": registry.ORL_MODEL_ID, "previous_face_model_id": None}), encoding="utf-8")
    monkeypatch.setattr(registry, "DATA_DIR", data)
    monkeypatch.setattr(registry, "MODEL_DIR", models)
    monkeypatch.setattr(registry, "DEPLOYMENT_DIR", deployment)
    monkeypatch.setattr(registry, "FACE_CATALOG_PATH", catalog)
    monkeypatch.setattr(registry, "ACTIVE_FACE_REGISTRY_PATH", active_file)

    entry = registry.register_lfw_candidate(source_lfw, model_dir=models, data_dir=data, catalog_path=catalog)
    deployed = data / entry["artifact_path"]
    assert hashlib.sha256(deployed.read_bytes()).hexdigest() == lfw_hash == entry["sha256"]
    assert active_file.exists() and json.loads(active_file.read_text())["active_face_model_id"] == registry.ORL_MODEL_ID
    registered = json.loads(catalog.read_text())["models"]
    assert registered[registry.ORL_MODEL_ID]["status"] == "Backup"
    assert registered[registry.LFW_MODEL_ID]["status"] == "Candidate"

    registry.activate_face_model(registry.LFW_MODEL_ID)
    assert registry.load_active_face_model()["threshold"] == pytest.approx(0.5091415136190468)
    registry.rollback_face_model(registry.ORL_MODEL_ID)
    restored = registry.load_active_face_model()
    assert restored["model_id"] == registry.ORL_MODEL_ID
    assert restored["threshold"] == pytest.approx(0.4753581686720394)
    assert hashlib.sha256(source_lfw.read_bytes()).hexdigest() == lfw_hash
    assert hashlib.sha256(orl_deployed.read_bytes()).hexdigest() == orl_hash


def test_threshold_override_is_atomic_reloadable_and_rolls_back_without_artifact_changes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    models = data / "models"
    deployments = models / "deployments"
    lfw_path = deployments / "lfw.joblib"
    orl_path = deployments / "orl.joblib"
    deployments.mkdir(parents=True)
    shutil.copyfile(LFW_SOURCE_ARTIFACT, lfw_path)
    shutil.copyfile(SOURCE_ARTIFACT, orl_path)
    lfw_hash = hashlib.sha256(lfw_path.read_bytes()).hexdigest()
    orl_hash = hashlib.sha256(orl_path.read_bytes()).hexdigest()
    catalog = deployments / "face_models.json"
    pointer = models / "active_face_model.json"
    catalog.write_text(json.dumps({"schema_version": 1, "models": {
        registry.LFW_MODEL_ID: {"model_id": registry.LFW_MODEL_ID,
            "model_version": "lfw-test", "status": "Active", "artifact_path": "models/deployments/lfw.joblib",
            "sha256": lfw_hash, "feature_profile": "improved_v2", "decision_protocol": "gallery_mean_v1",
            "threshold": 0.5091415136190468},
        registry.ORL_MODEL_ID: {"model_id": registry.ORL_MODEL_ID,
            "model_version": "orl-test", "status": "Backup", "artifact_path": "models/deployments/orl.joblib",
            "sha256": orl_hash, "feature_profile": "improved_v2", "decision_protocol": "gallery_mean_v1",
            "threshold": 0.4753581686720394},
    }}), encoding="utf-8")
    pointer.write_text(json.dumps({"schema_version": 1, "active_face_model_id": registry.LFW_MODEL_ID,
        "previous_face_model_id": registry.ORL_MODEL_ID}), encoding="utf-8")
    monkeypatch.setattr(registry, "DATA_DIR", data)
    monkeypatch.setattr(registry, "MODEL_DIR", models)
    monkeypatch.setattr(registry, "FACE_CATALOG_PATH", catalog)
    monkeypatch.setattr(registry, "ACTIVE_FACE_REGISTRY_PATH", pointer)

    changed = registry.update_active_face_threshold(0.57)
    assert changed["previous_threshold"] == pytest.approx(0.5091415136190468)
    assert registry.load_active_face_model()["threshold"] == pytest.approx(0.57)
    persisted = json.loads(pointer.read_text(encoding="utf-8"))
    assert persisted["threshold_override"] == pytest.approx(0.57)
    assert persisted["threshold_history"][-1]["threshold"] == pytest.approx(0.5091415136190468)
    assert registry.list_face_models()["models"][0]["threshold"] == pytest.approx(0.57)

    restored = registry.rollback_active_face_threshold()
    assert restored["threshold"] == pytest.approx(0.5091415136190468)
    assert registry.load_active_face_model()["threshold"] == pytest.approx(0.5091415136190468)
    assert hashlib.sha256(lfw_path.read_bytes()).hexdigest() == lfw_hash
    assert hashlib.sha256(orl_path.read_bytes()).hexdigest() == orl_hash

    with TestClient(main.app) as client:
        response = client.post("/api/models/face/threshold", json={"threshold": 0.57})
        assert response.status_code == 200, response.text
        assert response.json()["threshold"] == pytest.approx(0.57)
        assert response.json()["previous_threshold"] == pytest.approx(0.5091415136190468)
        registry_response = client.get("/api/models/face/registry")
        active_entry = next(row for row in registry_response.json()["models"] if row["is_active"])
        assert active_entry["threshold"] == pytest.approx(0.57)


@pytest.mark.parametrize("score,expected", [(0.569999, False), (0.57, True), (0.8, True)])
def test_manual_threshold_decision_boundary_is_inclusive(score, expected):
    from app.verification import is_accepted_at_threshold
    assert is_accepted_at_threshold(score, 0.57) is expected


def test_invalid_manual_thresholds_are_rejected_without_changing_pointer(tmp_path):
    pointer = tmp_path / "active.json"
    pointer.write_text(json.dumps({"schema_version": 1, "active_face_model_id": registry.LFW_MODEL_ID,
        "threshold_override": 0.5091415}), encoding="utf-8")
    before = pointer.read_bytes()
    for value in (-0.01, 1.01, float("nan")):
        with pytest.raises(registry.FaceModelRegistryError, match="between 0 and 1"):
            registry.update_active_face_threshold(value, registry_path=pointer)
    assert pointer.read_bytes() == before


def test_face_verification_endpoint_uses_saved_threshold_override_for_boundary_decisions(tmp_path, monkeypatch):
    from app import sqlite_storage as database
    data = tmp_path / "data"
    deployments = data / "models" / "deployments"
    deployments.mkdir(parents=True)
    artifact_path = deployments / "lfw.joblib"
    shutil.copyfile(LFW_SOURCE_ARTIFACT, artifact_path)
    artifact_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    catalog = deployments / "face_models.json"
    pointer = data / "models" / "active_face_model.json"
    catalog.write_text(json.dumps({"schema_version": 1, "models": {
        registry.LFW_MODEL_ID: {"model_id": registry.LFW_MODEL_ID, "model_version": "lfw-boundary-test",
            "status": "Active", "artifact_path": "models/deployments/lfw.joblib", "sha256": artifact_hash,
            "feature_profile": "improved_v2", "decision_protocol": "gallery_mean_v1",
            "threshold": 0.5091415136190468}
    }}), encoding="utf-8")
    pointer.write_text(json.dumps({"schema_version": 1, "active_face_model_id": registry.LFW_MODEL_ID,
        "threshold_override": 0.57, "threshold_history": [{"model_id": registry.LFW_MODEL_ID,
        "threshold": 0.5091415136190468, "saved_utc": "test"}]}), encoding="utf-8")
    monkeypatch.setattr(registry, "DATA_DIR", data)
    monkeypatch.setattr(registry, "MODEL_DIR", data / "models")
    monkeypatch.setattr(registry, "FACE_CATALOG_PATH", catalog)
    monkeypatch.setattr(registry, "ACTIVE_FACE_REGISTRY_PATH", pointer)
    monkeypatch.setattr(database, "DB_PATH", data / "test.sqlite3")
    monkeypatch.setattr(main, "SAMPLE_DIR", data / "samples")
    monkeypatch.setattr(main, "extract_features", _mock_features)
    score_values = iter([0.569999, 0.57])
    def controlled_score(model, refs, probe):
        value = next(score_values)
        return ([{"sample_id": ref["sample_id"], "score": value} for ref in refs], value)
    monkeypatch.setattr(main, "score_gallery", controlled_score)

    with TestClient(main.app) as client:
        assert client.post("/api/users", json={"user_id": "threshold-boundary",
            "display_name": "Boundary", "consent": True}).status_code == 201
        for index in range(3):
            ref = data / "samples" / f"r{index}.bin"
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_bytes(bytes([index + 1, 111]))
            with database.connect() as db:
                db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?)",
                    (f"ref-{index}", "threshold-boundary", "face", "s1", main.now(), str(ref),
                     json.dumps({"enrollment_role": "reference"})))
        first = client.post("/api/verify/face", data={"user_id": "threshold-boundary", "algorithm": "svm"},
            files={"file": ("below.jpg", b"probe-a", "image/jpeg")})
        second = client.post("/api/verify/face", data={"user_id": "threshold-boundary", "algorithm": "svm"},
            files={"file": ("at.jpg", b"probe-b", "image/jpeg")})
    assert first.status_code == second.status_code == 200
    assert first.json()["threshold"] == second.json()["threshold"] == pytest.approx(0.57)
    assert first.json()["decision"] == "REJECTED"
    assert second.json()["decision"] == "ACCEPTED"
    assert registry.load_active_face_model()["threshold"] == pytest.approx(0.57)


def test_missing_and_incompatible_face_artifacts_are_rejected(tmp_path):
    with pytest.raises(registry.FaceModelRegistryError, match="missing"):
        registry.validate_face_artifact(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.joblib"
    joblib.dump({"model": "not-a-pipeline", "result": {}}, bad)
    with pytest.raises(registry.FaceModelRegistryError, match="metadata|Pipeline"):
        registry.validate_face_artifact(bad)


def _register_into_temp(tmp_path):
    models = tmp_path / "data" / "models"
    data = tmp_path / "data"
    models.mkdir(parents=True, exist_ok=True)
    # Temporary opaque legacy-shaped artifacts exercise backup registration without
    # reading or depending on any production model files.
    joblib.dump({"result": {"threshold": 0.4}, "feature_profile": "legacy_v1"}, models / "face_svm.joblib")
    joblib.dump({"result": {"threshold": 0.5}, "feature_profile": "legacy_v1"}, models / "face_random_forest.joblib")
    catalog = models / "deployments" / "face_models.json"
    registry_file = models / "active_face_model.json"
    metadata = registry.register_orl_candidate(
        SOURCE_ARTIFACT, model_dir=models, data_dir=data, catalog_path=catalog
    )
    return models, data, catalog, registry_file, metadata


def test_candidate_registration_activation_resolution_and_rollback_are_atomic(tmp_path, monkeypatch):
    models, data, catalog, active_file, candidate = _register_into_temp(tmp_path)
    deployed = data / candidate["artifact_path"]
    assert deployed.exists()
    assert hashlib.sha256(deployed.read_bytes()).hexdigest() == candidate["sha256"]
    assert not active_file.exists()

    with pytest.raises(registry.FaceModelRegistryError, match="not registered"):
        registry.activate_face_model(
            "missing-model", catalog_path=catalog, registry_path=active_file, data_dir=data
        )
    assert not active_file.exists()

    activated = registry.activate_face_model(
        candidate["model_id"], catalog_path=catalog, registry_path=active_file, data_dir=data
    )
    assert activated["active_face_model_id"] == candidate["model_id"]
    monkeypatch.setattr(registry, "DATA_DIR", data)
    monkeypatch.setattr(registry, "MODEL_DIR", models)
    monkeypatch.setattr(registry, "FACE_CATALOG_PATH", catalog)
    monkeypatch.setattr(registry, "ACTIVE_FACE_REGISTRY_PATH", active_file)
    loaded = registry.load_active_face_model()
    assert loaded["model_id"] == candidate["model_id"]
    assert loaded["threshold"] == pytest.approx(0.4753581686720394)
    assert loaded["decision_protocol"] == "gallery_mean_v1"

    legacy_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (models / "face_svm.joblib", models / "face_random_forest.joblib")
    }
    rolled = registry.rollback_face_model(
        "backup_legacy_face_svm",
        catalog_path=catalog,
        registry_path=active_file,
        data_dir=data,
    )
    assert rolled["active_face_model_id"] == "backup_legacy_face_svm"
    with pytest.raises(registry.FaceModelRegistryError, match="legacy Backup"):
        registry.load_active_face_model()
    assert legacy_hashes == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (models / "face_svm.joblib", models / "face_random_forest.joblib")
    }
    assert list(active_file.parent.glob(".active_face_model.json.*.tmp")) == []


def _mock_active_artifact():
    return {
        "model": object(),
        "threshold": 0.4753581686720394,
        "model_id": "test-active-model",
        "model_version": "test-version",
        "feature_profile": "improved_v2",
        "algorithm": "svm",
        "registry_status": "Active",
        "registry_metadata": {"descriptor": "HOG + uniform LBP", "training_dataset": "ORL test fixture"},
    }


def _mock_features(modality, raw, profile):
    assert modality == "face"
    assert profile == "improved_v2"
    marker = raw[0] if raw else 0
    vector = np.full(8110, marker / 255.0, dtype=np.float32)
    quality = {
        "detected": True,
        "faces_detected": 1,
        "feature_dimension": 8110,
        "feature_blocks": {"hog": 8100, "lbp": 10},
        "brightness_mean": 100,
        "warnings": [],
    }
    return vector, quality


def test_four_image_enrollment_and_face_verification_keep_probe_out_of_gallery(monkeypatch):
    monkeypatch.setattr(main, "load_active_face_model", _mock_active_artifact)
    monkeypatch.setattr(main, "extract_features", _mock_features)
    score_calls = []

    def score(model, references, probe):
        score_calls.append([item["sample_id"] for item in references])
        assert len(references) == 3
        scores = [0.50, 0.52, 0.54]
        details = [
            {"sample_id": ref["sample_id"], "session_id": ref["session_id"], "score": value}
            for ref, value in zip(references, scores)
        ]
        return details, float(np.mean(scores))

    monkeypatch.setattr(main, "score_gallery", score)
    monkeypatch.setattr(main, "train", lambda *a, **k: (_ for _ in ()).throw(AssertionError("enrollment must not train")))
    with TestClient(main.app) as client:
        created = client.post("/api/users", json={
            "user_id": "gallery-enroll-test", "display_name": "Test Person", "consent": True,
        })
        assert created.status_code == 201
        files = [
            ("reference_1", ("r1.pgm", b"\x10one", "image/x-portable-graymap")),
            ("reference_2", ("r2.pgm", b"\x20two", "image/x-portable-graymap")),
            ("reference_3", ("r3.pgm", b"\x30three", "image/x-portable-graymap")),
            ("consistency_probe", ("p4.pgm", b"\x40probe", "image/x-portable-graymap")),
        ]
        enrolled = client.post(
            "/api/enrollment/face", data={"user_id": "gallery-enroll-test"}, files=files
        )
        assert enrolled.status_code == 200, enrolled.text
        enrollment = enrolled.json()
        assert enrollment["decision"] == "ACCEPTED"
        assert enrollment["stored"] is True
        assert enrollment["gallery_size"] == 3
        assert enrollment["individual_reference_scores"][0]["score"] == pytest.approx(0.50)
        assert enrollment["mean_score"] == pytest.approx(0.52)
        assert enrollment["threshold"] == pytest.approx(0.4753581686720394)
        assert enrollment["consistency_probe_added_to_gallery"] is False
        with main.connect() as db:
            rows = db.execute(
                "SELECT sample_id,quality FROM samples WHERE user_id=? AND modality='face'",
                ("gallery-enroll-test",),
            ).fetchall()
        roles = {json.loads(row["quality"])["enrollment_role"] for row in rows}
        assert len(rows) == 4
        assert roles == {"reference", "consistency_probe"}

        verified = client.post(
            "/api/verify/face",
            data={"user_id": "gallery-enroll-test", "algorithm": "svm"},
            files={"file": ("query.pgm", b"\x50query", "image/x-portable-graymap")},
        )
        assert verified.status_code == 200, verified.text
        result = verified.json()
        assert result["model_id"] == "test-active-model"
        assert result["model_version"] == "test-version"
        assert result["feature_profile"] == "improved_v2"
        assert result["decision_protocol"] == "gallery_mean_v1"
        assert result["gallery_size"] == 3
        assert result["mean_score"] == pytest.approx(0.52)
        assert result["decision"] == "ACCEPTED"
        assert len(score_calls[-1]) == 3
        assert enrollment["stored_consistency_probe_sample_id"] not in score_calls[-1]


def test_failed_consistency_check_stores_none_of_four_files(monkeypatch):
    monkeypatch.setattr(main, "load_active_face_model", _mock_active_artifact)
    monkeypatch.setattr(main, "extract_features", _mock_features)
    monkeypatch.setattr(
        main, "score_gallery",
        lambda model, refs, probe: (
            [{"sample_id": row["sample_id"], "score": 0.2} for row in refs], 0.2
        ),
    )
    with TestClient(main.app) as client:
        client.post("/api/users", json={
            "user_id": "gallery-reject-test", "display_name": "Rejected", "consent": True,
        })
        files = [
            (name, (f"{name}.pgm", bytes([i]) + b"unique", "image/x-portable-graymap"))
            for i, name in enumerate(
                ("reference_1", "reference_2", "reference_3", "consistency_probe"), 1
            )
        ]
        response = client.post(
            "/api/enrollment/face", data={"user_id": "gallery-reject-test"}, files=files
        )
        assert response.status_code == 200
        assert response.json()["decision"] == "REJECTED"
        assert response.json()["stored"] is False
        with main.connect() as db:
            count = db.execute(
                "SELECT COUNT(*) FROM samples WHERE user_id=?", ("gallery-reject-test",)
            ).fetchone()[0]
        assert count == 0


def test_duplicate_enrollment_files_are_rejected_before_storage(monkeypatch):
    monkeypatch.setattr(main, "load_active_face_model", _mock_active_artifact)
    monkeypatch.setattr(main, "extract_features", _mock_features)
    with TestClient(main.app) as client:
        client.post("/api/users", json={
            "user_id": "gallery-duplicate-test", "display_name": "Duplicate", "consent": True,
        })
        same = b"\x11duplicate"
        files = [
            ("reference_1", ("a.pgm", same, "image/x-portable-graymap")),
            ("reference_2", ("b.pgm", same, "image/x-portable-graymap")),
            ("reference_3", ("c.pgm", b"\x22third", "image/x-portable-graymap")),
            ("consistency_probe", ("d.pgm", b"\x33fourth", "image/x-portable-graymap")),
        ]
        response = client.post(
            "/api/enrollment/face", data={"user_id": "gallery-duplicate-test"}, files=files
        )
        assert response.status_code == 422
        with main.connect() as db:
            assert db.execute(
                "SELECT COUNT(*) FROM samples WHERE user_id=?", ("gallery-duplicate-test",)
            ).fetchone()[0] == 0


@pytest.mark.parametrize("modality", ["voice", "fingerprint"])
def test_face_registry_does_not_change_voice_or_fingerprint_model_loading(monkeypatch, modality):
    monkeypatch.setattr(main, "load_active_face_model", lambda: (_ for _ in ()).throw(
        AssertionError("non-face verification must not load face registry")
    ))
    seen = []
    fake_model = object()
    monkeypatch.setattr(main, "load_gallery_model", lambda m, a, model_id=None: (
        seen.append((m, a)) or {
            "model": fake_model, "threshold": 0.4, "model_id": f"{modality}-model",
            "feature_profile": "improved_v2", "calibration_valid": True,
        }
    ))
    monkeypatch.setattr(main, "extract_features", lambda m, raw, profile: (
        np.array([0.2, 0.7], dtype=np.float32), {"feature_profile": profile}
    ))
    monkeypatch.setattr(main, "score_gallery", lambda model, refs, probe: (
        [{"sample_id": refs[0]["sample_id"], "score": 0.8}], 0.8
    ))
    with TestClient(main.app) as client:
        client.post("/api/users", json={
            "user_id": f"nonface-{modality}", "display_name": "Non-face", "consent": True,
        })
        stored = main.SAMPLE_DIR / f"{modality}.bin"
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_bytes(b"reference")
        with main.connect() as db:
            db.execute(
                "INSERT INTO samples VALUES(?,?,?,?,?,?,?)",
                ("one-ref", f"nonface-{modality}", modality, "s1", "2026-01-01T00:00:00Z",
                 str(stored), "{}"),
            )
        response = client.post(
            f"/api/verify/{modality}",
            data={"user_id": f"nonface-{modality}", "algorithm": "svm"},
            files={"file": ("query.bin", b"query", "application/octet-stream")},
        )
        assert response.status_code == 200, response.text
        assert response.json()["accepted"] is True
        assert seen == [(modality, "svm")]

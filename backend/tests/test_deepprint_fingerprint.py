import hashlib
import json
import sqlite3

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.services.fingerprint.deepprint.dataset import inventory_images, split_subjects
from app.services.fingerprint.deepprint.embedding_cache import EmbeddingCache
from app.services.fingerprint.deepprint.pair_features import build_pair_features
from app.services.fingerprint.deepprint.research import select_min_hter, trials_for_partition, train_svm
from app.services.fingerprint.deepprint.runtime import deployment_status
from app.services.fingerprint.deepprint.template_builder import aggregate_references


def test_pair_representation_dimension_and_finite_values():
    a = np.arange(512, dtype=np.float32)
    b = a[::-1].copy()
    pair = build_pair_features(a, b)
    assert pair.shape == (1025,)
    assert np.isfinite(pair).all()
    assert pair[-1] == pytest.approx(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))


def test_pair_features_reject_incompatible_or_nonfinite_embeddings():
    with pytest.raises(ValueError):
        build_pair_features(np.ones(4), np.ones(3))
    with pytest.raises(ValueError):
        build_pair_features(np.array([np.nan]), np.ones(1))


@pytest.mark.parametrize("strategy", ["mean", "normalized_mean", "medoid"])
def test_template_aggregators_require_exactly_four_and_return_expected_shape(strategy):
    references = np.array([[1, 0], [1, 0], [0.9, 0.1], [0.8, 0.2]], dtype=np.float32)
    result = aggregate_references(references, strategy)
    assert result.shape == (2,)
    assert np.isfinite(result).all()
    if strategy == "normalized_mean":
        assert np.linalg.norm(result) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        aggregate_references(references[:3], strategy)


def test_four_reference_trials_and_svm_contract():
    rng = np.random.default_rng(44)
    rows, embeddings = [], {}
    for subject in range(6):
        for finger in range(2):
            identity = f"s{subject}::f{finger}"
            center = np.zeros(8, dtype=np.float32)
            center[(subject + finger) % 8] = 4
            for impression in range(6):
                sample_id = f"{identity}::{impression}"
                rows.append({"sample_id": sample_id, "subject_id": f"s{subject}",
                             "finger_id": f"f{finger}", "fingerprint_identity": identity,
                             "impression_id": str(impression)})
                embeddings[sample_id] = center + rng.normal(0, .02, 8)
    split = split_subjects(rows, seed=17)
    groups = split["subject_ids"]
    assert not set(groups["train"]) & set(groups["validation"])
    assert not set(groups["train"]) & set(groups["test"])
    x_train, y_train, train_trials = trials_for_partition(
        [r for r in rows if r["subject_id"] in groups["train"]], embeddings, seed=2)
    x_valid, y_valid, _ = trials_for_partition(
        [r for r in rows if r["subject_id"] in groups["validation"]], embeddings, seed=3)
    assert x_train.shape[1] == 17
    assert set(y_train) == {0, 1}
    assert all(item["label"] == int(item["actual_fingerprint_identity"] == item["claimed_fingerprint_identity"])
               for item in train_trials)
    model = train_svm(x_train, y_train, kernel="linear", c=1)
    calibration = select_min_hter(model.decision_function(x_valid), y_valid)
    assert 0 <= calibration["far"] <= 1 and 0 <= calibration["frr"] <= 1


def test_dataset_inventory_hashes_and_does_not_guess_identity(tmp_path):
    root = tmp_path / "fixture"
    root.mkdir()
    image = np.full((20, 30), 140, dtype=np.uint8)
    encoded, content = cv2.imencode(".png", image)
    (root / "mystery_name.png").write_bytes(content.tobytes())
    (root / "copy.png").write_bytes(content.tobytes())
    rows = inventory_images(root)
    assert len(rows) == 2
    assert rows[0]["sha256"] == hashlib.sha256(content.tobytes()).hexdigest()
    assert all(row["subject_id"] is None for row in rows)
    assert sum(row["duplicate_of"] is not None for row in rows) == 1


def test_missing_model_package_fails_closed(tmp_path):
    status = deployment_status(tmp_path / "not-present")
    assert status["available"] is False
    assert status["status"] == "MODEL_UNAVAILABLE"


def test_preprocessing_runs_without_torchvision(monkeypatch):
    import sys
    from app.services.fingerprint.deepprint.encoder import preprocess_image_bytes

    image = np.zeros((128, 96), dtype=np.uint8)
    image[:, 42:54] = 220
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    monkeypatch.setitem(sys.modules, "torchvision", None)
    tensor = preprocess_image_bytes(encoded.tobytes())
    assert tuple(tensor.shape) == (1, 299, 299)
    assert bool(__import__("torch").isfinite(tensor).all())


def test_embedding_cache_is_keyed_by_source_model_and_preprocessing(tmp_path):
    cache = EmbeddingCache(tmp_path / "embeddings")
    vector = np.array([0.2, 0.3, 0.4], dtype=np.float32)
    metadata = cache.put(vector, source_sha256="a" * 64, model_sha256="b" * 64,
                         preprocessing_version="official-v1", fingerprint_identity="subject1::right-index",
                         dataset_name="fixture")
    loaded = cache.get(source_sha256="a" * 64, model_sha256="b" * 64, preprocessing_version="official-v1")
    assert np.array_equal(loaded, vector)
    assert metadata["embedding_dimension"] == 3
    assert cache.get(source_sha256="a" * 64, model_sha256="b" * 64,
                     preprocessing_version="different") is None


def test_package_status_checks_checkpoint_and_svm_hashes(tmp_path):
    package = tmp_path / "package"
    (package / "manifests").mkdir(parents=True)
    (package / "pretrained").mkdir()
    (package / "svm").mkdir()
    checkpoint = package / "pretrained" / "encoder.bin"
    classifier = package / "svm" / "candidate.joblib"
    checkpoint.write_bytes(b"checkpoint-fixture")
    classifier.write_bytes(b"svm-fixture")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {"checkpoint_path": "pretrained/encoder.bin", "checkpoint_sha256": sha(checkpoint),
                "checkpoint_license_verified": True, "svm_validation_status": "validated",
                "svm_path": "svm/candidate.joblib", "svm_sha256": sha(classifier),
                "embedding_dimension": 512, "pair_dimension": 1025, "threshold": 0.4,
                "verification_protocol": "four_reference_template_v1",
                "encoder_frozen": True, "encoder_weight_updates": False,
                "official_runtime_adapter_verified": False}
    (package / "manifests" / "model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    status = deployment_status(package)
    assert status["available"] is False
    assert "adapter" in status["reason"].lower()
    manifest["svm_sha256"] = "0" * 64
    (package / "manifests" / "model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert "SVM artifact SHA-256" in deployment_status(package)["reason"]


def test_unavailable_status_and_enrollment_fail_closed(tmp_path, monkeypatch):
    from app.main import app
    import app.api.routes.fingerprint_deepprint as route
    from app.services.fingerprint.deepprint.runtime import FingerprintModelUnavailable
    monkeypatch.setattr(route, "deployment_status", lambda: {"available": False, "status": "MODEL_UNAVAILABLE", "reason": "test missing assets"})
    def unavailable():
        raise FingerprintModelUnavailable("test missing assets")
    monkeypatch.setattr(route, "require_deployment", unavailable)
    client = TestClient(app)
    status = client.get("/api/fingerprint/deepprint/status")
    assert status.status_code == 200
    assert status.json()["available"] is False
    response = client.post("/api/fingerprint/deepprint/enrollment", data={"user_id": "fixture", "consent": "true"}, files={
        "reference_1": ("a.png", b"a", "image/png"),
        "reference_2": ("b.png", b"b", "image/png"),
        "reference_3": ("c.png", b"c", "image/png"),
        "reference_4": ("d.png", b"d", "image/png"),
    })
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "MODEL_UNAVAILABLE"
    assert not list((tmp_path / "__api_isolated_storage").rglob("*.png"))


def _fake_deepprint(monkeypatch):
    import app.api.routes.fingerprint_deepprint as route
    from app.services.fingerprint.deepprint.runtime import FingerprintModelUnavailable
    class Encoder:
        def encode_bytes(self, raw):
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError("Unreadable test image")
            value = int(image[0, 0])
            vector = np.zeros(512, dtype=np.float32)
            vector[value % 512] = 1.0
            return vector
    class Classifier:
        def decision_function(self, pair):
            return pair[:, -1]
    manifest = {"model_id": "test-deepprint", "version": "test-version",
                "checkpoint_sha256": "a" * 64, "svm_sha256": "b" * 64,
                "threshold": 0.4, "aggregation_strategy": "mean"}
    monkeypatch.setattr(route, "require_deployment", lambda: (manifest, Encoder(), Classifier()))
    return manifest


def _png(value):
    image = np.full((64, 64), value, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_demo_api_four_reference_gallery_summary_verification_and_privacy(tmp_path, monkeypatch):
    from app.main import app
    from app.sqlite_storage import connect, init_db
    _fake_deepprint(monkeypatch)
    init_db()
    with connect() as db:
        db.execute("INSERT INTO participants VALUES(?,?,?,?)", ("fp_owner", "Fingerprint Owner", 1, "2026-11-12T00:00:00Z"))
        db.execute("INSERT INTO participants VALUES(?,?,?,?)", ("fp_other", "Other Participant", 1, "2026-11-12T00:00:00Z"))
    client = TestClient(app)
    values = [10, 20, 30, 40]
    enrolled = client.post("/api/fingerprint/deepprint/enrollment",
        data={"user_id": "fp_owner", "consent": "true"},
        files={f"reference_{i+1}": (f"r{i+1}.png", _png(value), "image/png") for i, value in enumerate(values)})
    assert enrolled.status_code == 200, enrolled.text
    assert enrolled.json()["reference_count"] == 4
    assert enrolled.json()["mean_template_status"] == "READY"
    summary = client.get("/api/fingerprint/deepprint/enrollment", params={"user_id": "fp_owner"})
    assert summary.json()["reference_count"] == 4
    assert summary.json()["mean_template_status"] == "READY"
    other = client.get("/api/fingerprint/deepprint/enrollment", params={"user_id": "fp_other"})
    assert other.json()["reference_count"] == 0
    verified = client.post("/api/fingerprint/deepprint/verify", data={"user_id": "fp_owner"},
                           files={"file": ("genuine.png", _png(20), "image/png")})
    assert verified.status_code == 200, verified.text
    assert verified.json()["decision"] == "ACCEPTED"
    assert verified.json()["reference_count"] == 4
    impostor = client.post("/api/fingerprint/deepprint/verify", data={"user_id": "fp_owner"},
                           files={"file": ("impostor.png", _png(100), "image/png")})
    assert impostor.status_code == 200
    assert impostor.json()["decision"] == "REJECTED"
    invalid_probe = client.post("/api/fingerprint/deepprint/verify", data={"user_id": "fp_owner"},
                                files={"file": ("empty.tif", b"", "image/tiff")})
    assert invalid_probe.status_code == 422
    assert invalid_probe.json()["detail"]["code"] == "INVALID_IMAGE"
    other_gallery = client.post("/api/fingerprint/deepprint/verify", data={"user_id": "fp_other"},
                                files={"file": ("probe.png", _png(20), "image/png")})
    assert other_gallery.status_code == 409
    root = tmp_path / "__api_isolated_storage" / "data" / "private_deepprint_galleries"
    gallery_files = list(root.rglob("*.npz"))
    assert len(gallery_files) == 1
    with np.load(gallery_files[0], allow_pickle=False) as archive:
        assert set(archive.files) == {"reference_embeddings", "mean_template", "metadata"}
        metadata = json.loads(archive["metadata"].tobytes().decode())
        assert metadata["reference_count"] == 4
    assert all(_png(value) not in gallery_files[0].read_bytes() for value in values)


def test_duplicate_refs_and_failed_replacement_preserve_existing_gallery(tmp_path, monkeypatch):
    from app.main import app
    from app.sqlite_storage import connect, init_db
    import app.api.routes.fingerprint_deepprint as route
    _fake_deepprint(monkeypatch)
    init_db()
    with connect() as db:
        db.execute("INSERT INTO participants VALUES(?,?,?,?)", ("fp_safe", "Safe", 1, "2026-11-12T00:00:00Z"))
    client = TestClient(app)
    duplicate = _png(11)
    response = client.post("/api/fingerprint/deepprint/enrollment",
        data={"user_id": "fp_safe", "consent": "true"},
        files={f"reference_{i}": (f"r{i}.png", duplicate if i > 2 else _png(i), "image/png") for i in range(1,5)})
    assert response.status_code == 422
    successful = client.post("/api/fingerprint/deepprint/enrollment",
        data={"user_id": "fp_safe", "consent": "true"},
        files={f"reference_{i+1}": (f"r{i+1}.png", _png(value), "image/png") for i, value in enumerate([1,2,3,4])})
    assert successful.status_code == 200
    with connect() as db:
        old_path = db.execute("SELECT private_path FROM deepprint_fingerprint_galleries WHERE user_id='fp_safe'").fetchone()[0]
    old_file = tmp_path / "__api_isolated_storage" / "data" / "private_deepprint_galleries" / old_path
    old_bytes = old_file.read_bytes()
    failed = client.post("/api/fingerprint/deepprint/enrollment",
        data={"user_id": "fp_safe", "consent": "true", "replace_existing": "true"},
        files={f"reference_{i+1}": (f"bad{i+1}.png", b"not-an-image", "image/png") for i in range(4)})
    assert failed.status_code == 422
    with connect() as db:
        current_path = db.execute("SELECT private_path FROM deepprint_fingerprint_galleries WHERE user_id='fp_safe'").fetchone()[0]
    assert current_path == old_path
    assert old_file.read_bytes() == old_bytes

    with monkeypatch.context() as patcher:
        def fail_gallery_write(*_args, **_kwargs):
            raise OSError("controlled storage failure")
        patcher.setattr(route, "_save_gallery", fail_gallery_write)
        failed_storage = client.post("/api/fingerprint/deepprint/enrollment",
            data={"user_id": "fp_safe", "consent": "true", "replace_existing": "true"},
            files={f"reference_{i+1}": (f"replacement{i+1}.png", _png(value), "image/png")
                   for i, value in enumerate([5, 6, 7, 8])})
        assert failed_storage.status_code == 500
        assert failed_storage.json()["detail"]["code"] == "ENROLLMENT_STORAGE_FAILED"
    with connect() as db:
        assert db.execute("SELECT private_path FROM deepprint_fingerprint_galleries WHERE user_id='fp_safe'").fetchone()[0] == old_path
    assert old_file.read_bytes() == old_bytes

    replaced = client.post("/api/fingerprint/deepprint/enrollment",
        data={"user_id": "fp_safe", "consent": "true", "replace_existing": "true"},
        files={f"reference_{i+1}": (f"replacement{i+1}.png", _png(value), "image/png")
               for i, value in enumerate([5, 6, 7, 8])})
    assert replaced.status_code == 200
    with connect() as db:
        new_path = db.execute("SELECT private_path FROM deepprint_fingerprint_galleries WHERE user_id='fp_safe'").fetchone()[0]
    new_file = tmp_path / "__api_isolated_storage" / "data" / "private_deepprint_galleries" / new_path
    assert new_path != old_path and new_file.is_file()
    assert not old_file.exists()


def test_additive_gallery_schema_enforces_four_references():
    from app.sqlite_storage import connect, init_db
    init_db()
    with connect() as db:
        db.execute("INSERT INTO participants VALUES(?,?,?,?)", ("fp_fixture", "Fixture", 1, "2026-01-01T00:00:00Z"))
        columns = {row["name"] for row in db.execute("PRAGMA table_info(deepprint_fingerprint_galleries)")}
        assert {"user_id", "private_path", "model_id", "aggregation_strategy", "reference_count", "threshold"} <= columns
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO deepprint_fingerprint_galleries VALUES(?,?,?,?,?,?,?,?,?,?)",
                       ("fp_fixture", "private/a.npz", "model", "hash", "preprocess", "mean", 3, 0.5,
                        "2026-01-01T00:00:00Z", "ready"))


def test_gallery_threshold_migration_preserves_rows_and_allows_svc_margin():
    from app.sqlite_storage import connect, init_db

    with connect() as db:
        db.execute("CREATE TABLE participants (user_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, consent INTEGER NOT NULL, enrolled_at TEXT NOT NULL)")
        db.execute("INSERT INTO participants VALUES(?,?,?,?)", ("margin_owner", "Margin Owner", 1, "2026-01-01T00:00:00Z"))
        db.execute("""CREATE TABLE deepprint_fingerprint_galleries (
            user_id TEXT PRIMARY KEY REFERENCES participants(user_id) ON DELETE CASCADE,
            private_path TEXT NOT NULL, model_id TEXT NOT NULL, model_sha256 TEXT NOT NULL,
            preprocessing_version TEXT NOT NULL, aggregation_strategy TEXT NOT NULL,
            reference_count INTEGER NOT NULL CHECK(reference_count = 4),
            threshold REAL NOT NULL CHECK(threshold >= 0 AND threshold <= 1),
            enrolled_at TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('ready','legacy','unavailable'))
        )""")
        db.execute("INSERT INTO deepprint_fingerprint_galleries VALUES(?,?,?,?,?,?,?,?,?,?)",
                   ("margin_owner", "private/existing.npz", "old_model", "hash", "prep", "mean", 4,
                    0.4, "2026-01-01T00:00:00Z", "ready"))

    init_db()

    with connect() as db:
        old = db.execute("SELECT * FROM deepprint_fingerprint_galleries WHERE user_id='margin_owner'").fetchone()
        assert old["private_path"] == "private/existing.npz"
        assert old["threshold"] == pytest.approx(0.4)
        db.execute("INSERT INTO participants VALUES(?,?,?,?)", ("margin_new", "Margin New", 1, "2026-01-01T00:00:00Z"))
        db.execute("INSERT INTO deepprint_fingerprint_galleries VALUES(?,?,?,?,?,?,?,?,?,?)",
                   ("margin_new", "private/new.npz", "deepprint", "hash", "prep", "mean", 4,
                    -0.26239420896066934, "2026-01-02T00:00:00Z", "ready"))
        assert db.execute("SELECT threshold FROM deepprint_fingerprint_galleries WHERE user_id='margin_new'").fetchone()[0] == pytest.approx(-0.26239420896066934)

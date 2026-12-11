"""Route every API test through its own temporary SQLite database."""
from pathlib import Path

import pytest
import numpy as np


# Capture the configured production location before any test monkeypatches config.
def _configured_database_path() -> Path:
    import app.config as config
    return Path(config.DB_PATH).resolve()


PRODUCTION_DB_PATH = _configured_database_path()


def make_table(seed=0, n_users=4, n_sessions=4, dim=12, spread=0.7, prefix="u"):
    """Small deterministic session-aware feature table for service tests."""
    rng = np.random.default_rng(seed)
    users, sessions, rows = [], [], []
    centers = rng.normal(0, 3.0, size=(n_users, dim))
    for session_no in range(1, n_sessions + 1):
        session_id = f"s{session_no:03d}"
        for user_no in range(n_users):
            for _ in range(6):
                users.append(f"{prefix}{user_no}")
                sessions.append(session_id)
                rows.append(centers[user_no] + rng.normal(0, spread, size=dim))
    return np.asarray(users), np.asarray(sessions), np.asarray(rows, dtype=np.float64)


@pytest.fixture
def table():
    return make_table()


@pytest.fixture(autouse=True)
def isolate_api_storage(tmp_path, monkeypatch):
    import app.config as config
    import app.sqlite_storage as sqlite_storage
    import app.main as main
    import app.verification as verification
    import app.model_registry as registry

    data_dir = tmp_path / "__api_isolated_storage" / "data"
    sample_dir = data_dir / "samples"
    model_dir = data_dir / "models"
    sample_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    test_db = (data_dir / "verisense-test.sqlite3").resolve()
    if test_db == PRODUCTION_DB_PATH or not test_db.is_relative_to(tmp_path.resolve()):
        raise RuntimeError(f"Refusing to run a test against non-temporary SQLite path: {test_db}")
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "DB_PATH", test_db)
    monkeypatch.setattr(config, "SAMPLE_DIR", sample_dir)
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)
    monkeypatch.setattr(sqlite_storage, "DB_PATH", test_db)
    monkeypatch.setattr(sqlite_storage, "TEST_DB_ROOT", tmp_path.resolve())
    monkeypatch.setattr(main, "SAMPLE_DIR", sample_dir)
    monkeypatch.setattr(verification, "MODEL_DIR", model_dir)
    monkeypatch.setattr(registry, "DATA_DIR", data_dir)
    monkeypatch.setattr(registry, "MODEL_DIR", model_dir)
    monkeypatch.setattr(registry, "DEPLOYMENT_DIR", model_dir / "deployments")
    monkeypatch.setattr(registry, "FACE_CATALOG_PATH", model_dir / "deployments" / "face_models.json")
    monkeypatch.setattr(registry, "ACTIVE_FACE_REGISTRY_PATH", model_dir / "active_face_model.json")

    yield test_db

    # Test setup must not redirect the app back to its configured production DB.
    if Path(sqlite_storage.DB_PATH).resolve() == PRODUCTION_DB_PATH:
        raise RuntimeError("A test changed the SQLite target back to the production database.")

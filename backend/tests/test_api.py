from fastapi.testclient import TestClient
from app.main import app
from app import sqlite_storage
import pytest
from tests.conftest import PRODUCTION_DB_PATH


def test_pytest_sqlite_guard_rejects_non_temporary_database(monkeypatch):
    original = sqlite_storage.DB_PATH
    monkeypatch.setattr(sqlite_storage, "DB_PATH", PRODUCTION_DB_PATH)
    with pytest.raises(RuntimeError, match="Refusing SQLite access during pytest"):
        with sqlite_storage.connect():
            pass
    monkeypatch.setattr(sqlite_storage, "DB_PATH", original)
    with sqlite_storage.connect() as db:
        assert db.execute("SELECT 1").fetchone()[0] == 1

def test_consent_is_required_before_enrollment():
    with TestClient(app) as client:
        response=client.post('/api/users',json={'user_id':'consent_test','display_name':'Consent Test','consent':False})
        assert response.status_code==400

def test_health_reports_local_classical_pipeline():
    with TestClient(app) as client:
        response=client.get('/api/health')
        assert response.status_code==200
        assert response.json()=={'status':'ok','processing':'local','deep_learning':False}

def test_fixed_verification_routes_precede_dynamic_modality_route():
    paths=[route.path for route in app.routes]
    dynamic=paths.index('/api/verify/{modality}')
    assert paths.index('/api/verify/fusion')<dynamic
    assert paths.index('/api/verify/hierarchical')<dynamic

def test_preprocessing_preview_rejects_incompatible_profile():
    with TestClient(app) as client:
        response=client.post('/api/preprocess/voice?profile=face_lbp_v2',files={'file':('input.bin',b'bad bytes','application/octet-stream')})
        assert response.status_code==422
        assert 'Unsupported voice preview profile' in response.json()['detail']

def test_verification_returns_conflict_for_legacy_artifact(monkeypatch):
    import app.main as main
    from app.model_registry import FaceModelRegistryError
    monkeypatch.setattr(main,"load_active_face_model",lambda: (_ for _ in ()).throw(
        FaceModelRegistryError("No active face model is configured; no legacy fallback was attempted.")))
    with TestClient(app) as client:
        response=client.post('/api/verify/face',data={'user_id':'p1','algorithm':'svm'},
                             files={'file':('probe.png',b'not decoded because model compatibility is checked first','image/png')})
    assert response.status_code==409
    assert 'no legacy fallback' in response.json()['detail']

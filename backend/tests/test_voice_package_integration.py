from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.services.voice.access import issue_session
from app.services.voice.ecapa_runtime import (ECAPA_PACKAGE_ROOT, EXPECTED_SKLEARN,
                                                IntegratedVoiceRuntime, verify_ecapa_package)
from app.services.voice.package_runtime import PACKAGE_ROOT, VoiceRuntime
from app.services.voice.voice_gallery import (load_ecapa_gallery, save_ecapa_gallery,
                                               template_from_references)


class FakeIntegratedVoiceRuntime:
    model_version = "fixture-ecapa-four-reference-v1"
    command_ready = True
    command_error = None
    command_candidate = "OPEN_DASHBOARD"
    command_calls = 0
    extract_calls = 0
    last_command_raw = None
    root = PACKAGE_ROOT
    manifest = {"model": "ECAPA-TDNN + SVM"}
    policy = {"score_type": "fixture SVM margin"}
    feature_config_id = "fixture-config-v1"

    def __init__(self):
        self.speaker = SimpleNamespace(_template=template_from_references)

    def extract(self, raw: bytes, *, enrollment: bool = False):
        self.extract_calls += 1
        if len(raw) < 3:
            raise ValueError("fixture audio too short")
        values = np.zeros(192, dtype=np.float32)
        values[raw[0] % 192] = 1.0
        return values, {"category": "GOOD", "duration_sec": 4.0, "recorded_duration_sec": 4.0}, hashlib.sha256(raw).hexdigest()

    def score(self, gallery, query):
        refs = gallery["reference_embeddings"] if isinstance(gallery, dict) else gallery
        mean_score = 0.6 if getattr(self, "speaker_decision", "ACCEPTED") == "REJECTED" else 0.7
        threshold = 0.6839905422523274
        return {"reference_cosine_similarities": [float(np.dot(row, query)) for row in refs],
                "mean_score": mean_score, "threshold": threshold,
                "decision": "ACCEPTED" if mean_score >= threshold else "REJECTED",
                "score_type": "fixture SVM margin", "aggregation_method": "normalized_mean_template_v1"}

    def classify_command(self, raw):
        self.command_calls += 1
        self.last_command_raw = raw
        if not raw:
            raise ValueError("Command recording is empty. Record a short spoken phrase.")
        if raw == b"invalid-audio":
            raise ValueError("Could not decode command audio. Upload a valid WAV, FLAC, or OGG recording.")
        return {"candidate": self.command_candidate, "score": 1.5,
                "score_type": "fixture margin", "open_set_ready": False, "preview_only": True}

    def load_gallery(self, path, user_id):
        return load_ecapa_gallery(path, user_id, self.model_version)

    def gallery_status(self, path, user_id):
        from app.services.voice.voice_gallery import inspect_voice_gallery
        return inspect_voice_gallery(path, user_id, expected_model_version=self.model_version)


def _participant_session(user_id="voice_user"):
    from app.sqlite_storage import connect
    from app.main import now
    with connect() as db:
        db.execute("INSERT INTO participants VALUES(?,?,1,?)", (user_id, "Voice User", now()))
        token, expiry = issue_session(db, user_id, "test_face_auth")
    return token, expiry


def _four_files(seed=0, *, offset=0):
    return {f"sample_{i}": (f"{i}.wav", bytes([offset + i + seed, 17, 23, 44]), "audio/wav")
            for i in range(1, 5)}


@pytest.fixture
def api_client(monkeypatch):
    import app.main as main
    fake = FakeIntegratedVoiceRuntime()
    monkeypatch.setattr(IntegratedVoiceRuntime, "load", lambda cls=None, **kwargs: fake)
    with TestClient(main.app) as client:
        main.app.state.voice_runtime = fake
        yield client, fake


def test_ecapa_package_checksums_and_svm_contract():
    checked = verify_ecapa_package(ECAPA_PACKAGE_ROOT)
    assert len(checked) == 12
    assert checked["speaker_verification/speaker_ecapa_pair_svm.joblib"] == "ffc7011591e9735528fb9104779e7360be443153a7d8c404bde45c6746a8f87a"
    manifest = json.loads((ECAPA_PACKAGE_ROOT / "model_manifest.json").read_text(encoding="utf-8"))
    policy = json.loads((ECAPA_PACKAGE_ROOT / "speaker_verification/threshold_policy.json").read_text(encoding="utf-8"))
    assert manifest["embedding_dimension"] == 192
    assert manifest["pair_feature_dimension"] == 385
    assert manifest["enrollment_references"] == 4
    assert policy["global_threshold"] == pytest.approx(0.6839905422523274)
    bundle = joblib.load(ECAPA_PACKAGE_ROOT / "speaker_verification/speaker_ecapa_pair_svm.joblib")
    assert bundle["classifier"].n_features_in_ == 385
    assert bundle["pair_feature_order"] == ["abs_difference_192", "elementwise_product_192", "cosine_similarity_1"]


def test_real_ecapa_checkpoint_loads_and_emits_finite_192d_embedding_when_runtime_is_compatible():
    import sklearn
    if sklearn.__version__ != EXPECTED_SKLEARN:
        pytest.skip(f"Real ECAPA loader requires isolated sklearn {EXPECTED_SKLEARN}, found {sklearn.__version__}.")
    runtime = IntegratedVoiceRuntime.load(load_command_model=False)
    embedding = runtime.speaker.encoder.encode_batch(
        __import__("torch").zeros((1, 32000)), normalize=True
    ).detach().float().cpu().numpy().reshape(-1)
    assert embedding.shape == (192,)
    assert np.isfinite(embedding).all()
    assert np.linalg.norm(embedding) > 0


def test_four_reference_normalized_mean_template_and_private_gallery(api_client):
    client, _ = api_client
    token, _ = _participant_session("gallery_owner")
    response = client.post("/api/voice/enrollment", headers={"X-Voice-Session": token},
                           data={"consent": "true"}, files=_four_files())
    assert response.status_code == 201, response.text
    assert response.json()["reference_count"] == 4
    assert response.json()["mean_template_ready"] is True
    assert response.json()["raw_audio_retained"] is False
    from app.sqlite_storage import connect
    with connect() as db:
        row = db.execute("SELECT path,model_version,sample_hashes FROM voice_galleries WHERE user_id=?", ("gallery_owner",)).fetchone()
    gallery = load_ecapa_gallery(row["path"], "gallery_owner", "fixture-ecapa-four-reference-v1")
    assert gallery["reference_embeddings"].shape == (4, 192)
    assert gallery["mean_embedding"].shape == (192,)
    assert np.linalg.norm(gallery["mean_embedding"]) == pytest.approx(1.0)
    assert row["model_version"] == "fixture-ecapa-four-reference-v1"
    assert len(json.loads(row["sample_hashes"])) == 4
    status = client.get("/api/voice/enrollment", headers={"X-Voice-Session": token}).json()
    assert status["reference_count"] == 4 and status["mean_template_ready"] is True
    assert len(list(Path(row["path"]).parent.glob("*.wav"))) == 0
    with np.load(row["path"], allow_pickle=False) as stored:
        assert "raw_audio" not in stored.files


def test_exactly_four_recordings_are_required_and_duplicates_rejected(api_client):
    client, _ = api_client
    token, _ = _participant_session("incomplete_owner")
    three = {key: value for key, value in _four_files().items() if key != "sample_4"}
    incomplete = client.post("/api/voice/enrollment", headers={"X-Voice-Session": token},
                             data={"consent": "true"}, files=three)
    assert incomplete.status_code == 422
    duplicate = ("same.wav", b"identical-recording", "audio/wav")
    duplicated = client.post("/api/voice/enrollment", headers={"X-Voice-Session": token},
                             data={"consent": "true"},
                             files={"sample_1": duplicate, "sample_2": duplicate,
                                    "sample_3": ("3.wav", b"third-unique", "audio/wav"),
                                    "sample_4": ("4.wav", b"fourth-unique", "audio/wav")})
    assert duplicated.status_code == 422
    assert client.get("/api/voice/enrollment", headers={"X-Voice-Session": token}).json()["gallery_exists"] is False


def test_gallery_mean_is_normalized_mean_of_all_four_vectors():
    refs = np.zeros((4, 192), dtype=np.float32)
    refs[0, 0] = 1.0; refs[1, 1] = 1.0; refs[2, 2] = 1.0; refs[3, 3] = 1.0
    mean = template_from_references(refs)
    expected = np.zeros(192, dtype=np.float32); expected[:4] = 0.5
    assert mean.shape == (192,)
    assert np.allclose(mean, expected)
    assert np.linalg.norm(mean) == pytest.approx(1.0)


def test_private_gallery_isolation_checks_owner_and_version(tmp_path, monkeypatch):
    import app.config as config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    refs = np.eye(4, 192, dtype=np.float32)
    mean = template_from_references(refs)
    path_a = save_ecapa_gallery("account_a", refs, mean, ["a", "b", "c", "d"], ["GOOD"] * 4,
                                model_id="ECAPA", model_version="v1", feature_config_id="cfg1")
    path_b = save_ecapa_gallery("account_b", refs, mean, ["e", "f", "g", "h"], ["GOOD"] * 4,
                                model_id="ECAPA", model_version="v1", feature_config_id="cfg1")
    assert path_a != path_b and path_a.parent != path_b.parent
    with pytest.raises(ValueError):
        load_ecapa_gallery(path_a, "account_b", "v1")
    with pytest.raises(ValueError):
        load_ecapa_gallery(path_a, "account_a", "v2")


def test_enrollment_replacement_is_explicit_and_failed_attempt_preserves_old_gallery(api_client):
    client, _ = api_client
    token, _ = _participant_session("replace_owner")
    headers = {"X-Voice-Session": token}
    first = client.post("/api/voice/enrollment", headers=headers, data={"consent": "true"}, files=_four_files())
    assert first.status_code == 201
    from app.sqlite_storage import connect
    with connect() as db:
        old_path = db.execute("SELECT path FROM voice_galleries WHERE user_id=?", ("replace_owner",)).fetchone()["path"]
    denied = client.post("/api/voice/enrollment", headers=headers, data={"consent": "true"}, files=_four_files(offset=20))
    assert denied.status_code == 409
    failed_files = _four_files(offset=40)
    failed_files["sample_3"] = ("bad.wav", b"x", "audio/wav")
    failed = client.post("/api/voice/enrollment", headers=headers,
                         data={"consent": "true", "replace_existing": "true"}, files=failed_files)
    assert failed.status_code == 422
    assert Path(old_path).is_file()
    status = client.get("/api/voice/enrollment", headers=headers).json()
    assert status["reference_count"] == 4 and status["mean_template_ready"] is True
    replaced = client.post("/api/voice/enrollment", headers=headers,
                           data={"consent": "true", "replace_existing": "true"}, files=_four_files(offset=80))
    assert replaced.status_code == 201
    assert replaced.json()["replaced_previous_gallery"] is True
    assert not Path(old_path).exists()


def test_participant_summary_reads_private_gallery_count_and_template_status(api_client):
    client, _ = api_client
    token, _ = _participant_session("summary_owner")
    enrolled = client.post("/api/voice/enrollment", headers={"X-Voice-Session": token},
                          data={"consent": "true"}, files=_four_files())
    assert enrolled.status_code == 201
    people = client.get("/api/users").json()
    summary = next(person for person in people if person["user_id"] == "summary_owner")
    assert summary["samples"]["voice"] == 4
    assert summary["voice_gallery"]["mean_template_ready"] is True
    assert summary["voice_gallery"]["status"] == "ready"


def test_legacy_three_reference_gallery_is_reported_3_of_4_and_preserved(api_client):
    client, _ = api_client
    token, _ = _participant_session("legacy_owner")
    from app.services.voice.package_runtime import save_gallery
    from app.sqlite_storage import connect
    old_path = save_gallery("legacy_owner", np.ones((3, 124), dtype=np.float64))
    with connect() as db:
        db.execute("INSERT INTO voice_galleries VALUES(?,?,?,?,?)",
                   ("legacy_owner", str(old_path), "fixture-voice-v1", "2026-01-01T00:00:00+00:00", '["old1","old2","old3"]'))
    status = client.get("/api/voice/enrollment", headers={"X-Voice-Session": token}).json()
    assert status["status"] == "legacy"
    assert status["reference_count"] == 3 and status["mean_template_ready"] is False
    assert Path(old_path).exists()
    failed_files = _four_files(offset=20); failed_files["sample_2"] = ("bad.wav", b"a", "audio/wav")
    failed = client.post("/api/voice/enrollment", headers={"X-Voice-Session": token},
                         data={"consent": "true", "replace_existing": "true"}, files=failed_files)
    assert failed.status_code == 422 and Path(old_path).exists()


def test_known_commands_require_speaker_gate_permission_confirmation_and_cancel(api_client):
    client, runtime = api_client
    token, _ = _participant_session("command_owner")
    headers = {"X-Voice-Session": token}
    enrollment = client.post("/api/voice/enrollment", headers=headers,
                             data={"consent": "true"}, files=_four_files())
    assert enrollment.status_code == 201
    verified = client.post("/api/voice/verify", headers=headers,
                           files={"file": ("speaker.wav", b"long-speaker-verification-sample", "audio/wav")})
    assert verified.status_code == 200 and verified.json()["accepted"] is True
    raw = ("phrase.wav", b"spoken-command-audio", "audio/wav")
    runtime.command_candidate = "UNKNOWN_PHRASE"
    unknown = client.post("/api/voice/commands/preview", headers=headers, files={"file": raw})
    assert unknown.json()["outcome"] == "unknown_phrase"
    runtime.command_candidate = "OPEN_DASHBOARD"
    denied = client.post("/api/voice/commands/preview", headers=headers, files={"file": raw})
    assert denied.json()["outcome"] == "denied"
    from app.sqlite_storage import connect
    with connect() as db:
        db.execute("INSERT INTO voice_command_permissions VALUES(?,?,1)", ("command_owner", "OPEN_DASHBOARD"))
    preview = client.post("/api/voice/commands/preview", headers=headers, files={"file": raw})
    assert preview.json()["action"]["operation"] == "read"
    action_id = preview.json()["action"]["action_id"]
    not_confirmed = client.post("/api/voice/commands/confirm", headers=headers,
                                json={"action_id": action_id, "confirmed": False})
    assert not_confirmed.status_code == 400
    cancelled = client.post("/api/voice/commands/cancel", headers=headers, json={"action_id": action_id})
    assert cancelled.json()["outcome"] == "cancelled"
    assert client.post("/api/voice/commands/confirm", headers=headers,
                       json={"action_id": action_id, "confirmed": True}).status_code == 404
    preview = client.post("/api/voice/commands/preview", headers=headers, files={"file": raw})
    confirmed = client.post("/api/voice/commands/confirm", headers=headers,
                            json={"action_id": preview.json()["action"]["action_id"], "confirmed": True})
    assert confirmed.json()["outcome"] == "executed"
    assert confirmed.json()["action"]["operation"] == "read"


def test_command_recognition_never_runs_when_speaker_verification_rejects(api_client):
    client, runtime = api_client
    token, _ = _participant_session("speaker_gate_owner")
    headers = {"X-Voice-Session": token}
    enrolled = client.post("/api/voice/enrollment", headers=headers,
                           data={"consent": "true"}, files=_four_files())
    assert enrolled.status_code == 201
    accepted = client.post("/api/voice/verify", headers=headers,
                           files={"file": ("speaker.wav", b"accepted-speaker-sample", "audio/wav")})
    assert accepted.status_code == 200 and accepted.json()["accepted"] is True
    runtime.speaker_decision = "REJECTED"
    before = runtime.command_calls
    result = client.post("/api/voice/verify", headers=headers,
                         files={"file": ("speaker.wav", b"long-speaker-verification-sample", "audio/wav")})
    assert result.status_code == 200 and result.json()["decision"] == "REJECTED"
    from app.services.voice.access import hash_token
    from app.sqlite_storage import connect
    with connect() as db:
        assert db.execute("SELECT 1 FROM speaker_authorizations WHERE token_hash=?", (hash_token(token),)).fetchone() is None
    preview = client.post("/api/voice/commands/preview", headers=headers,
                          files={"file": ("phrase.wav", b"short", "audio/wav")})
    assert preview.status_code == 401 and "Speaker verification is required" in preview.json()["detail"]
    assert runtime.command_calls == before


def test_cross_account_gallery_access_is_derived_from_server_session(api_client):
    client, _ = api_client
    owner_token, _ = _participant_session("owner_account")
    other_token, _ = _participant_session("other_account")
    enrolled = client.post("/api/voice/enrollment", headers={"X-Voice-Session": owner_token},
                           data={"consent": "true", "user_id": "other_account"}, files=_four_files())
    assert enrolled.status_code == 201 and enrolled.json()["participant_id"] == "owner_account"
    response = client.post("/api/voice/verify", headers={"X-Voice-Session": other_token},
                           files={"file": ("q.wav", b"query-sample", "audio/wav")})
    assert response.status_code == 409


def test_successful_voice_verification_uses_four_reference_template_and_returns_decision(api_client):
    client, _ = api_client
    token, _ = _participant_session("verification_owner")
    headers = {"X-Voice-Session": token}
    enrolled = client.post("/api/voice/enrollment", headers=headers,
                           data={"consent": "true"}, files=_four_files())
    assert enrolled.status_code == 201
    response = client.post("/api/voice/verify", headers=headers,
                           files={"file": ("query.wav", b"query-audio-data", "audio/wav")})
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "ACCEPTED" and body["accepted"] is True
    assert body["gallery_size"] == 4
    assert body["decision_protocol"] == "ecapa_four_reference_mean_template_v1"
    assert body["mean_template_ready"] is True
    assert len(body["reference_cosine_similarities"]) == 4
    assert body["speaker_authorization_expires_at"]


def test_frontend_equivalent_short_multipart_request_reaches_whisper_adapter_without_ecapa_recheck(api_client):
    client, runtime = api_client
    token, _ = _participant_session("short_command_owner")
    headers = {"X-Voice-Session": token}
    assert client.post("/api/voice/enrollment", headers=headers, data={"consent": "true"}, files=_four_files()).status_code == 201
    assert client.post("/api/voice/verify", headers=headers,
                       files={"file": ("speaker.wav", b"sufficient-speaker-recording", "audio/wav")}).json()["accepted"]
    before_extract = runtime.extract_calls
    short_clip = b"short command fixture bytes"
    response = client.post("/api/voice/commands/preview", headers=headers,
                           files={"file": ("command.wav", short_clip, "audio/wav")})
    assert response.status_code == 200
    assert runtime.last_command_raw == short_clip
    assert runtime.extract_calls == before_extract


def test_command_preview_requires_fresh_server_speaker_authorization(api_client):
    from app.services.voice.access import SPEAKER_AUTH_REQUIRED_DETAIL, hash_token
    from app.sqlite_storage import connect
    client, _ = api_client
    token, _ = _participant_session("authorization_owner")
    headers = {"X-Voice-Session": token}
    assert client.post("/api/voice/enrollment", headers=headers, data={"consent": "true"}, files=_four_files()).status_code == 201
    with connect() as db:
        db.execute("INSERT INTO speaker_authorizations VALUES(?,?,?,?,?)",
                   (hash_token(token), "authorization_owner", "2026-01-01T00:00:00+00:00", "2026-01-01T00:05:00+00:00", "fixture"))
    response = client.post("/api/voice/commands/preview", headers=headers,
                           files={"file": ("command.wav", b"short command", "audio/wav")})
    assert response.status_code == 401 and response.json()["detail"] == SPEAKER_AUTH_REQUIRED_DETAIL


def test_voice_command_multipart_validation_is_actionable_and_does_not_become_success(api_client):
    client, runtime = api_client
    missing = client.post("/api/voice/commands/preview", data={"audio": "not-a-file"})
    assert missing.status_code == 422
    assert "file: Field required" in missing.json()["detail"]
    invalid_content_type = client.post("/api/voice/commands/preview", json={"file": "not-multipart"})
    assert invalid_content_type.status_code == 422
    assert "file: Field required" in invalid_content_type.json()["detail"]
    token, _ = _participant_session("invalid_command_audio_owner")
    headers = {"X-Voice-Session": token}
    assert client.post("/api/voice/enrollment", headers=headers, data={"consent": "true"}, files=_four_files()).status_code == 201
    assert client.post("/api/voice/verify", headers=headers,
                       files={"file": ("speaker.wav", b"valid-speaker-sample", "audio/wav")}).json()["accepted"]
    invalid = client.post("/api/voice/commands/preview", headers=headers,
                          files={"file": ("clip.wav", b"invalid-audio", "audio/wav")})
    assert invalid.status_code == 422
    assert "Could not decode command audio" in invalid.json()["detail"]


def test_speaker_authorization_is_session_owner_scoped_and_not_from_face_session_alone(api_client):
    client, runtime = api_client
    owner_token, _ = _participant_session("speaker_auth_owner")
    other_token, _ = _participant_session("speaker_auth_other")
    owner_headers = {"X-Voice-Session": owner_token}
    assert client.post("/api/voice/enrollment", headers=owner_headers, data={"consent": "true"}, files=_four_files()).status_code == 201
    assert client.post("/api/voice/verify", headers=owner_headers,
                       files={"file": ("speaker.wav", b"valid-owner-sample", "audio/wav")}).json()["accepted"]
    other = client.post("/api/voice/commands/preview", headers={"X-Voice-Session": other_token},
                        files={"file": ("command.wav", b"short", "audio/wav")})
    assert other.status_code == 409 or other.status_code == 401


def test_impostor_voice_verification_returns_backend_rejection(api_client):
    client, runtime = api_client
    token, _ = _participant_session("impostor_verification_owner")
    headers = {"X-Voice-Session": token}
    enrolled = client.post("/api/voice/enrollment", headers=headers,
                           data={"consent": "true"}, files=_four_files())
    assert enrolled.status_code == 201
    runtime.speaker_decision = "REJECTED"
    response = client.post("/api/voice/verify", headers=headers,
                           files={"file": ("impostor.wav", b"independent-impostor-audio", "audio/wav")})
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "REJECTED" and body["accepted"] is False
    assert body["gallery_size"] == 4
    assert body["mean_score"] == pytest.approx(0.6)
    assert body["mean_score"] < body["threshold"]


def test_four_sample_enrollment_refreshes_idle_session_and_expiry_preserves_gallery(api_client):
    from app.services.voice.access import ABSOLUTE_TTL_SECONDS, IDLE_TTL_SECONDS, SESSION_EXPIRED_DETAIL, hash_token
    from app.sqlite_storage import connect
    assert IDLE_TTL_SECONDS == 300 and ABSOLUTE_TTL_SECONDS == 600
    client, _ = api_client
    token, _ = _participant_session("slow_enrollment_owner")
    old_activity = (datetime.now(timezone.utc) - timedelta(minutes=4)).isoformat()
    with connect() as db:
        db.execute("UPDATE voice_sessions SET last_seen_at=? WHERE token_hash=?", (old_activity, hash_token(token)))
    response = client.post("/api/voice/enrollment", headers={"X-Voice-Session": token},
                           data={"consent": "true"}, files=_four_files())
    assert response.status_code == 201
    with connect() as db:
        session = db.execute("SELECT last_seen_at FROM voice_sessions WHERE token_hash=?", (hash_token(token),)).fetchone()
        gallery = db.execute("SELECT path FROM voice_galleries WHERE user_id=?", ("slow_enrollment_owner",)).fetchone()
        db.execute("UPDATE voice_sessions SET last_seen_at=? WHERE token_hash=?",
                   ((datetime.now(timezone.utc) - timedelta(minutes=6)).isoformat(), hash_token(token)))
    assert datetime.fromisoformat(session["last_seen_at"]) > datetime.fromisoformat(old_activity)
    expired = client.get("/api/voice/enrollment", headers={"X-Voice-Session": token})
    assert expired.status_code == 401 and expired.json()["detail"] == SESSION_EXPIRED_DETAIL
    assert Path(gallery["path"]).is_file()


def test_exported_whisper_runtime_is_loaded_without_legacy_speaker_model():
    runtime = VoiceRuntime.load(load_command_model=True, load_speaker_model=False)
    assert runtime.speaker_model is None
    assert runtime.feature_module is None
    assert runtime.command_ready, runtime.command_error
    embedding = runtime.command_runtime.embed_waveform(np.zeros(16000, dtype=np.float32))
    assert embedding.shape == (768,)
    assert np.isfinite(embedding).all()
    assert runtime.command_runtime.open_set_ready is False
    import io
    import soundfile as sf
    t = np.arange(8000, dtype=np.float32) / 16000
    voiced = np.where(np.mod(t, 0.1) < 0.065, 0.35, 0.0) * (np.sin(2 * np.pi * 180 * t) + 0.35 * np.sin(2 * np.pi * 360 * t))
    buffer = io.BytesIO(); sf.write(buffer, voiced.astype(np.float32), 16000, format="WAV", subtype="PCM_16")
    # Actual frozen Whisper encoder + SVM path with a synthetic short waveform;
    # this is a runtime smoke test, not a recognized-command accuracy result.
    classified = runtime.classify_command(buffer.getvalue())
    assert classified["candidate"] in {"OPEN_DASHBOARD", "OPEN_ANALYTICS", "SHOW_PROFILE", "OPEN_REPORTS", "OPEN_HISTORY", "UNKNOWN_PHRASE"}
    assert classified["open_set_ready"] is False and classified["preview_only"] is True

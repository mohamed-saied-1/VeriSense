from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json
import sqlite3
import hashlib
import secrets
import hmac
import numpy as np
from typing import Any
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse
from .config import SAMPLE_DIR, MAX_UPLOAD_BYTES, ALLOWED_ORIGINS, DATA_DIR
from .sqlite_storage import connect, init_db
from .features import (EXTRACTORS, DEFAULT_PROFILE, LEGACY_PROFILE, early_fusion,
                       extract_features, preprocessing_preview, detect_face_regions)
from .verification import (train, compare_feature_profiles, load_gallery_model, list_model_artifacts,
                           ModelCompatibilityError, DECISION_PROTOCOL, score_gallery,
                           exact_file_replay, is_accepted_at_threshold)
from .dataset_audit import audit_dataset
from .model_registry import (
    FaceModelRegistryError,
    ORL_MODEL_ID,
    activate_face_model,
    list_face_models,
    load_active_face_model,
    rollback_face_model,
    rollback_active_face_threshold,
    update_active_face_threshold,
)
from .services.voice.package_runtime import COMMANDS, PACKAGE_ROOT, VoicePackageError
from .services.voice.ecapa_runtime import ECAPA_PACKAGE_ROOT, IntegratedVoiceRuntime, verify_ecapa_package
from .services.voice.voice_gallery import (inspect_voice_gallery, load_ecapa_gallery,
                                           private_gallery_root, save_ecapa_gallery)
from .services.voice.access import (ABSOLUTE_TTL_SECONDS, MAX_ACTIONS, hash_token as hash_voice_token,
                                    issue_session as issue_voice_session, require_session as require_voice_session,
                                    refresh_session_activity as refresh_voice_session_activity,
                                    set_speaker_authorization, clear_speaker_authorization,
                                    require_speaker_authorization)
from .api.routes.fingerprint_deepprint import router as deepprint_fingerprint_router
from .api.routes.early_fusion import router as early_fusion_research_router

ORL_COMPARISON_PATH = (DATA_DIR / "experiments" / "orl_gallery_mean_v1"
                       / "run_20261107T160315856420Z" / "comparison.json")
LFW_COMPARISON_PATH = (DATA_DIR / "experiments" / "lfw_classical_adaptive"
                       / "lfw_resume_20261108T055847752536Z" / "comparison.json")

@asynccontextmanager
async def lifespan(_app):
    init_db()
    try:
        _app.state.voice_runtime = IntegratedVoiceRuntime.load()
    except Exception as exc:
        # Keep unrelated face/fingerprint APIs available; voice APIs fail closed with 503.
        _app.state.voice_runtime = None
        _app.state.voice_runtime_error = f"{type(exc).__name__}: {exc}"
    yield

app=FastAPI(title="VeriSense API",version="0.1.0",description="Local biometric research prototype: traditional speaker verification and frozen Whisper-Tiny command embeddings.",lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=ALLOWED_ORIGINS,allow_credentials=False,allow_methods=["GET","POST","PUT","DELETE"],allow_headers=["*"])
app.include_router(deepprint_fingerprint_router)
app.include_router(early_fusion_research_router)

@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(_request: Request, exc: RequestValidationError):
    errors = []
    for error in exc.errors():
        field = ".".join(str(part) for part in error.get("loc", ()) if part not in {"body", "query", "header", "path"})
        errors.append({"field": field or "request", "message": str(error.get("msg", "Invalid value")),
                       "type": str(error.get("type", "validation_error"))})
    summary = "; ".join(f"{item['field']}: {item['message']}" for item in errors)
    return JSONResponse(status_code=422, content={"detail": f"Request validation failed: {summary}", "errors": errors})

class ParticipantIn(BaseModel):
    user_id: str = Field(min_length=1,max_length=80,pattern=r"^[a-zA-Z0-9_-]+$")
    display_name: str = Field(min_length=1,max_length=120)
    consent: bool

class ModelActivationIn(BaseModel):
    model_id: str = Field(min_length=1, max_length=180)

class ModelThresholdIn(BaseModel):
    threshold: float = Field(ge=0.0, le=1.0)

class VoiceActionConfirmation(BaseModel):
    action_id: str = Field(min_length=16, max_length=80)
    confirmed: bool

class VoiceActionTicket(BaseModel):
    action_id: str = Field(min_length=16, max_length=80)

class VoicePermissionUpdate(BaseModel):
    command_ids: list[str] = Field(default_factory=list, max_length=5)

def now(): return datetime.now(timezone.utc).isoformat()

def _voice_runtime(request: Request) -> IntegratedVoiceRuntime:
    runtime = getattr(request.app.state, "voice_runtime", None)
    if runtime is None:
        detail = getattr(request.app.state, "voice_runtime_error", "Voice model package is unavailable.")
        raise HTTPException(503, f"Voice model runtime is unavailable: {detail}")
    return runtime

def _voice_session(db, token: str | None):
    return require_voice_session(db, token)

def _refresh_voice_session(db, token: str | None):
    return refresh_voice_session_activity(db, token)

def _voice_gallery(db, user_id: str, runtime: IntegratedVoiceRuntime) -> tuple[sqlite3.Row, dict[str, Any]]:
    row = db.execute("SELECT * FROM voice_galleries WHERE user_id=?", (user_id,)).fetchone()
    if row is None:
        raise HTTPException(409, "This participant has not enrolled a four-reference ECAPA voice gallery.")
    try:
        if row["model_version"] != runtime.model_version:
            raise ValueError("Legacy three-reference gallery must be explicitly replaced with four ECAPA references.")
        gallery = runtime.load_gallery(row["path"], user_id)
        return row, gallery
    except Exception as exc:
        raise HTTPException(409, f"The private voice gallery is unavailable or incompatible: {exc}")

@app.get("/api/health")
def health(): return {"status":"ok","processing":"local","deep_learning":False}

@app.post("/api/users",status_code=201)
def create_user(data:ParticipantIn):
    if not data.consent: raise HTTPException(400,"Explicit consent is required before biometric enrollment.")
    try:
        with connect() as db: db.execute("INSERT INTO participants VALUES(?,?,?,?)",(data.user_id,data.display_name,1,now()))
    except sqlite3.IntegrityError: raise HTTPException(409,"That participant ID is already enrolled.")
    return {"user_id":data.user_id,"display_name":data.display_name,"consent":True}

@app.get("/api/voice/enrollment")
def voice_enrollment_status(request: Request, x_voice_session: str | None = Header(default=None)):
    runtime = _voice_runtime(request)
    with connect() as db:
        session = _voice_session(db, x_voice_session)
        gallery = db.execute("SELECT path,model_version,created_at,sample_hashes FROM voice_galleries WHERE user_id=?",
                             (session["user_id"],)).fetchone()
        gallery_info = (runtime.gallery_status(gallery["path"], session["user_id"])
                        if gallery else {"exists": False, "enrolled": False, "reference_count": 0,
                                         "mean_template_ready": False, "status": "not_enrolled"})
        session = _refresh_voice_session(db, x_voice_session)
        return {**gallery_info, "gallery_exists": gallery is not None,
                "enrolled": bool(gallery_info.get("enrolled")), "participant_id": session["user_id"],
                "reference_count": int(gallery_info.get("reference_count", 0)),
                "model_version": gallery["model_version"] if gallery else None,
                "enrolled_at": gallery["created_at"] if gallery else None,
                "re_enrollment_requires_explicit_confirmation": gallery is not None,
                "mean_template_status": "READY" if gallery_info.get("mean_template_ready") else "NOT READY"}

@app.post("/api/voice/enrollment", status_code=201)
async def enroll_voice(
    request: Request,
    consent: bool = Form(...),
    sample_1: UploadFile = File(...),
    sample_2: UploadFile = File(...),
    sample_3: UploadFile = File(...),
    sample_4: UploadFile = File(...),
    replace_existing: bool = Form(False),
    x_voice_session: str | None = Header(default=None),
):
    if consent is not True:
        raise HTTPException(400, "Explicit voice-biometric consent is required.")
    runtime = _voice_runtime(request)
    with connect() as db:
        session = _voice_session(db, x_voice_session)
        user_id = str(session["user_id"])
        participant = db.execute("SELECT consent FROM participants WHERE user_id=?", (user_id,)).fetchone()
        if participant is None or not participant["consent"]:
            raise HTTPException(403, "A consented participant session is required for voice enrollment.")
        existing = db.execute("SELECT path,model_version FROM voice_galleries WHERE user_id=?", (user_id,)).fetchone()
        if existing and not replace_existing:
            state = "legacy three-reference gallery" if existing["model_version"] != runtime.model_version else "voice gallery"
            raise HTTPException(409, f"A {state} already exists. Confirm explicit replacement after all four new references validate.")

    uploads = (sample_1, sample_2, sample_3, sample_4)
    vectors: list[np.ndarray] = []
    hashes: list[str] = []
    quality_summaries: list[dict] = []
    categories: list[str] = []
    for index, upload in enumerate(uploads, start=1):
        raw = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Voice recording {index} exceeds the 12 MB upload limit.")
        try:
            vector, quality, digest = runtime.extract(raw, enrollment=True)
        except ValueError as exc:
            raise HTTPException(422, f"Recording {index}: {exc}")
        if digest in hashes:
            raise HTTPException(422, "All four recordings must be distinct; duplicate audio was detected.")
        if any(float(np.dot(vector, prior)) >= 0.999999 for prior in vectors):
            raise HTTPException(422, "Two recordings produced near-identical ECAPA embeddings. Record four distinct clips.")
        hashes.append(digest)
        vectors.append(vector)
        quality_summaries.append({key: value for key, value in quality.items()
                                  if isinstance(value, (int, float, bool, str))})
        categories.append(str(quality.get("category", "UNKNOWN")))

    matrix = np.stack(vectors)
    mean_template = runtime.speaker._template(matrix)
    new_path = save_ecapa_gallery(
        user_id, matrix, mean_template, hashes, categories,
        model_id=str(runtime.manifest["model"]), model_version=runtime.model_version,
        feature_config_id=runtime.feature_config_id,
    )
    old_path: str | None = None
    created = now()
    try:
        with connect() as db:
            # Recheck after feature extraction to close a concurrent enrollment race.
            session = _refresh_voice_session(db, x_voice_session)
            if session["user_id"] != user_id:
                raise HTTPException(401, "The authenticated voice session changed during enrollment.")
            old = db.execute("SELECT path FROM voice_galleries WHERE user_id=?", (user_id,)).fetchone()
            if old and not replace_existing:
                raise HTTPException(409, "A voice gallery was enrolled concurrently. No gallery was replaced.")
            old_path = old["path"] if old else None
            db.execute("""INSERT INTO voice_galleries(user_id,path,model_version,created_at,sample_hashes)
                VALUES(?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET path=excluded.path,
                model_version=excluded.model_version,created_at=excluded.created_at,sample_hashes=excluded.sample_hashes""",
                (user_id, str(new_path), runtime.model_version, created, json.dumps(hashes)))
    except Exception:
        new_path.unlink(missing_ok=True)
        raise
    if old_path and old_path != str(new_path):
        old_file = Path(old_path).resolve()
        if old_file.is_relative_to(private_gallery_root().resolve()):
            old_file.unlink(missing_ok=True)
    return {"enrolled": True, "participant_id": user_id, "reference_count": 4,
            "mean_template_ready": True, "mean_template_status": "READY", "gallery_status": "ready",
            "model_version": runtime.model_version, "enrolled_at": created,
            "sample_quality": quality_summaries,
            "raw_audio_retained": False,
            "replaced_previous_gallery": bool(old_path)}

@app.post("/api/voice/verify")
async def verify_voice(
    request: Request,
    file: UploadFile = File(...),
    x_voice_session: str | None = Header(default=None),
):
    runtime = _voice_runtime(request)
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Voice recording exceeds the 12 MB upload limit.")
    with connect() as db:
        session = _voice_session(db, x_voice_session)
        user_id = str(session["user_id"])
        gallery_row, gallery = _voice_gallery(db, user_id, runtime)
        try:
            vector, quality, digest = runtime.extract(raw, enrollment=False)
            result = runtime.score(gallery, vector)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        accepted = result["decision"] == "ACCEPTED"
        authorization_expires_at = None
        if accepted:
            authorization_expires_at = set_speaker_authorization(
                db, x_voice_session or "", user_id, runtime.model_version
            )
        else:
            clear_speaker_authorization(db, x_voice_session)
        explanation = "ECAPA template score meets the packaged validation threshold." if accepted else "ECAPA template score is below the packaged validation threshold."
        _refresh_voice_session(db, x_voice_session)
        db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?)",
                   (str(uuid4()), user_id, "voice", "ecapa_tdnn_svm", int(accepted), result["mean_score"],
                    result["threshold"], now(), explanation))
        return {"participant_id": user_id, "decision": result["decision"], "accepted": accepted,
                "decision_protocol": "ecapa_four_reference_mean_template_v1",
                "aggregation_method": result["aggregation_method"],
                "reference_cosine_similarities": result["reference_cosine_similarities"],
                "template_score": result["mean_score"],
                "mean_score": result["mean_score"], "threshold": result["threshold"],
                "score_type": result["score_type"], "model_version": runtime.model_version,
                "gallery_size": 4, "reference_count": 4, "mean_template_ready": True,
                "quality": quality, "query_sha256": digest,
                "speaker_authorization_expires_at": authorization_expires_at,
                "reason": explanation, "open_set_calibration_ready": False,
                "security_note": "Research/demo use only; no liveness or anti-spoofing is provided."}

@app.post("/api/voice/commands/preview")
async def preview_voice_command(
    request: Request,
    file: UploadFile = File(...),
    x_voice_session: str | None = Header(default=None),
):
    runtime = _voice_runtime(request)
    if not runtime.command_ready:
        raise HTTPException(503, "Frozen Whisper command runtime is unavailable. Install backend/ml_artifacts package runtime dependencies.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Command audio exceeds the 12 MB upload limit.")
    with connect() as db:
        session = _voice_session(db, x_voice_session)
        user_id = str(session["user_id"])
        authorization = require_speaker_authorization(db, x_voice_session, user_id)
        try:
            command = runtime.classify_command(raw)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        candidate = command["candidate"]
        if candidate == "UNKNOWN_PHRASE":
            _refresh_voice_session(db, x_voice_session)
            return {"outcome": "unknown_phrase", "speaker_decision": "ACCEPTED",
                    "recognized_command": candidate, "action": None,
                    "speaker_authorized": True, "speaker_authorization_expires_at": authorization["expires_at"],
                    "reason": "UNKNOWN_PHRASE is always rejected; no action is available."}
        permitted = db.execute("SELECT granted FROM voice_command_permissions WHERE user_id=? AND command_id=?",
                               (user_id, candidate)).fetchone()
        if permitted is None or not permitted["granted"]:
            _refresh_voice_session(db, x_voice_session)
            return {"outcome": "denied", "speaker_decision": "ACCEPTED",
                    "recognized_command": candidate, "action": None,
                    "speaker_authorized": True, "speaker_authorization_expires_at": authorization["expires_at"],
                    "reason": "No database permission is granted for this command."}
        # The package path is fixed by the verified local runtime. Keep the
        # fallback for lightweight runtime adapters used by isolated tests.
        runtime_root = getattr(runtime, "root", PACKAGE_ROOT)
        catalog = json.loads((runtime_root / "command_catalog" / "verisense_command_catalog.json").read_text(encoding="utf-8"))
        action_id = secrets.token_urlsafe(24)
        created = datetime.now(timezone.utc)
        expires = created.timestamp() + 60
        expiry = datetime.fromtimestamp(expires, timezone.utc).isoformat()
        db.execute("INSERT INTO pending_voice_actions VALUES(?,?,?,?,?,?,0)",
                   (action_id, user_id, hash_voice_token(x_voice_session or ""), candidate,
                    created.isoformat(), expiry))
        definition = catalog[candidate]
        if definition.get("operation") != "read" or definition.get("requires_confirmation") is not True:
            raise HTTPException(403, "Only explicitly confirmed read-only Demo Mode navigation is supported.")
        _refresh_voice_session(db, x_voice_session)
        return {"outcome": "confirmation_required", "speaker_decision": "ACCEPTED",
                "speaker_authorized": True, "speaker_authorization_expires_at": authorization["expires_at"],
                "recognized_command": candidate, "command_phrase": definition["phrase"],
                "score": command["score"], "score_type": command["score_type"],
                "action": {"action_id": action_id, "action_type": definition["action_type"],
                           "target_key": definition["target_key"], "operation": "read",
                           "status": "CONFIRMATION_REQUIRED"},
                "expires_at": expiry, "reason": "Demo Mode: review and explicitly confirm this allowed in-app action.",
                "open_set_calibration_ready": False, "preview_only": True}

@app.post("/api/voice/commands/confirm")
def confirm_voice_command(
    body: VoiceActionConfirmation,
    x_voice_session: str | None = Header(default=None),
):
    if body.confirmed is not True:
        raise HTTPException(400, "Explicit action confirmation is required.")
    with connect() as db:
        session = _voice_session(db, x_voice_session)
        user_id = str(session["user_id"])
        token_hash = hash_voice_token(x_voice_session or "")
        require_speaker_authorization(db, x_voice_session, user_id)
        pending = db.execute("SELECT * FROM pending_voice_actions WHERE action_id=? AND user_id=? AND token_hash=?",
                             (body.action_id, user_id, token_hash)).fetchone()
        if pending is None or pending["consumed"]:
            raise HTTPException(404, "This action confirmation is missing, expired, or already used.")
        expires = datetime.fromisoformat(pending["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires <= datetime.now(timezone.utc):
            db.execute("UPDATE pending_voice_actions SET consumed=1 WHERE action_id=?", (body.action_id,))
            raise HTTPException(410, "The action confirmation expired. Preview the command again.")
        command_id = str(pending["command_id"])
        if command_id not in COMMANDS:
            raise HTTPException(403, "The command is not in the supported action allowlist.")
        granted = db.execute("SELECT granted FROM voice_command_permissions WHERE user_id=? AND command_id=?",
                             (user_id, command_id)).fetchone()
        if granted is None or not granted["granted"]:
            raise HTTPException(403, "Database permission was revoked or is not granted.")
        catalog = json.loads((PACKAGE_ROOT / "command_catalog" / "verisense_command_catalog.json").read_text(encoding="utf-8"))
        definition = catalog[command_id]
        if definition.get("operation") != "read" or definition.get("requires_confirmation") is not True:
            raise HTTPException(403, "Only explicitly confirmed read-only Demo Mode navigation is supported.")
        db.execute("UPDATE pending_voice_actions SET consumed=1 WHERE action_id=?", (body.action_id,))
        db.execute("UPDATE voice_sessions SET action_count=action_count+1 WHERE token_hash=?", (token_hash,))
        _refresh_voice_session(db, x_voice_session)
        return {"outcome": "executed", "command_id": command_id,
                "action": {"action_type": definition["action_type"], "target_key": definition["target_key"],
                           "operation": "read",
                           "status": "AUTHORIZED_ACTION_READY"},
                "executed": True, "reason": "Permission and explicit Demo Mode confirmation were verified server-side."}

@app.post("/api/voice/commands/cancel")
def cancel_voice_command(
    body: VoiceActionTicket,
    x_voice_session: str | None = Header(default=None),
):
    with connect() as db:
        session = _voice_session(db, x_voice_session)
        token_hash = hash_voice_token(x_voice_session or "")
        pending = db.execute(
            "SELECT * FROM pending_voice_actions WHERE action_id=? AND user_id=? AND token_hash=?",
            (body.action_id, session["user_id"], token_hash),
        ).fetchone()
        if pending is None or pending["consumed"]:
            raise HTTPException(404, "This action confirmation is missing, expired, or already used.")
        db.execute("UPDATE pending_voice_actions SET consumed=1 WHERE action_id=?", (body.action_id,))
        _refresh_voice_session(db, x_voice_session)
        return {"outcome": "cancelled", "action_id": body.action_id,
                "reason": "The pending Demo Mode navigation was cancelled and cannot be confirmed."}

@app.delete("/api/voice/session", status_code=204)
def end_voice_session(x_voice_session: str | None = Header(default=None)):
    with connect() as db:
        session = _voice_session(db, x_voice_session)
        clear_speaker_authorization(db, x_voice_session)
        db.execute("UPDATE voice_sessions SET revoked=1 WHERE token_hash=?", (session["token_hash"],))

@app.put("/api/voice/permissions/{user_id}")
def set_voice_permissions(user_id: str, body: VoicePermissionUpdate,
                          x_admin_token: str | None = Header(default=None)):
    expected = __import__("os").environ.get("VERISENSE_ADMIN_TOKEN", "")
    if not expected or not x_admin_token or not hmac.compare_digest(expected, x_admin_token):
        raise HTTPException(403, "Administrator token required to change voice-command permissions.")
    invalid = set(body.command_ids) - set(COMMANDS)
    if invalid:
        raise HTTPException(422, f"Unsupported command IDs: {sorted(invalid)}")
    with connect() as db:
        if not db.execute("SELECT 1 FROM participants WHERE user_id=? AND consent=1", (user_id,)).fetchone():
            raise HTTPException(404, "Consented participant not found.")
        db.execute("DELETE FROM voice_command_permissions WHERE user_id=?", (user_id,))
        db.executemany("INSERT INTO voice_command_permissions(user_id,command_id,granted) VALUES(?,?,1)",
                       [(user_id, command_id) for command_id in sorted(set(body.command_ids))])
        return {"user_id": user_id, "command_ids": sorted(set(body.command_ids)),
                "source": "administrator-updated SQLite permission table"}

@app.get("/api/users")
def users(request: Request):
    runtime = getattr(request.app.state, "voice_runtime", None)
    manifest_version = json.loads((ECAPA_PACKAGE_ROOT / "model_manifest.json").read_text(encoding="utf-8"))["model_version"]
    with connect() as db:
        people=db.execute("SELECT user_id,display_name,enrolled_at FROM participants ORDER BY enrolled_at DESC").fetchall()
        result = []
        for person in people:
            user_id = str(person["user_id"])
            counts = {m: db.execute("SELECT COUNT(*) FROM samples WHERE user_id=? AND modality=?",
                                    (user_id, m)).fetchone()[0] for m in EXTRACTORS}
            gallery = db.execute("SELECT path,model_version FROM voice_galleries WHERE user_id=?", (user_id,)).fetchone()
            if gallery:
                status = (runtime.gallery_status(gallery["path"], user_id) if runtime is not None
                          else inspect_voice_gallery(gallery["path"], user_id,
                                                    expected_model_version=manifest_version))
                counts["voice"] = int(status.get("reference_count", 0))
                voice_summary = {**status, "model_version": gallery["model_version"]}
            else:
                counts["voice"] = 0
                voice_summary = {"exists": False, "enrolled": False, "reference_count": 0,
                                 "mean_template_ready": False, "status": "not_enrolled"}
            result.append({**dict(person), "samples": counts, "voice_gallery": voice_summary})
        return result

@app.delete("/api/users/{user_id}")
def delete_user(user_id:str):
    with connect() as db:
        rows=db.execute("SELECT path FROM samples WHERE user_id=?",(user_id,)).fetchall()
        db.execute("DELETE FROM attempts WHERE user_id=?",(user_id,))
        cur=db.execute("DELETE FROM participants WHERE user_id=?",(user_id,))
    for row in rows: Path(row['path']).unlink(missing_ok=True)
    if not cur.rowcount: raise HTTPException(404,"Participant not found.")
    # A fitted classifier can retain information about the deleted participant.
    # Invalidate all modality artifacts and require fresh training after deletion.
    from .config import MODEL_DIR
    for artifact in MODEL_DIR.glob("*.joblib"):
        artifact.unlink(missing_ok=True)
    return {"deleted":True,"user_id":user_id}

@app.post("/api/samples/{modality}",status_code=201)
async def add_sample(modality:str,user_id:str=Form(...),session_id:str|None=Form(None),file:UploadFile=File(...)):
    if modality not in EXTRACTORS: raise HTTPException(404,"Unknown modality.")
    with connect() as db:
        if not db.execute("SELECT 1 FROM participants WHERE user_id=? AND consent=1",(user_id,)).fetchone(): raise HTTPException(404,"Consented participant not found.")
    raw=await file.read(MAX_UPLOAD_BYTES+1)
    if len(raw)>MAX_UPLOAD_BYTES: raise HTTPException(413,"Upload exceeds the 12 MB limit.")
    try: _,quality=EXTRACTORS[modality](raw)
    except Exception as e: raise HTTPException(422,str(e))
    sid=str(uuid4()); dest=SAMPLE_DIR/f"{sid}.bin"; dest.write_bytes(raw)
    with connect() as db: db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?)",(sid,user_id,modality,session_id or str(uuid4()),now(),str(dest),json.dumps(quality)))
    return {"sample_id":sid,"user_id":user_id,"modality":modality,"quality":quality}

@app.post("/api/enrollment/face")
async def enroll_face(
    user_id: str = Form(...),
    reference_1: UploadFile = File(...),
    reference_2: UploadFile = File(...),
    reference_3: UploadFile = File(...),
    consistency_probe: UploadFile = File(...),
):
    """Enroll three fixed gallery references after a separate fourth-image check."""
    try:
        artifact = load_active_face_model()
    except FaceModelRegistryError as exc:
        raise HTTPException(409, str(exc))
    if artifact.get("feature_profile") != "improved_v2":
        raise HTTPException(409, "Active face model does not use improved_v2 preprocessing.")

    uploads = [
        ("reference_1", reference_1), ("reference_2", reference_2),
        ("reference_3", reference_3), ("consistency_probe", consistency_probe),
    ]
    with connect() as db:
        participant = db.execute(
            "SELECT user_id FROM participants WHERE user_id=? AND consent=1", (user_id,)
        ).fetchone()
        if not participant:
            raise HTTPException(404, "Consented participant not found.")
        existing = db.execute(
            "SELECT sample_id FROM samples WHERE user_id=? AND modality='face'", (user_id,)
        ).fetchall()
        if existing:
            raise HTTPException(
                409, "This participant already has face samples. Use the existing sample workflow."
            )
        known_paths = db.execute(
            "SELECT path FROM samples WHERE modality='face' ORDER BY sample_id"
        ).fetchall()

    raw_files = []
    digests = set()
    for slot, upload in uploads:
        raw = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"{slot} exceeds the 12 MB limit.")
        digest = hashlib.sha256(raw).hexdigest()
        if digest in digests:
            raise HTTPException(422, "The four submitted images contain duplicate files.")
        digests.add(digest)
        raw_files.append((slot, upload.filename or slot, raw, digest))

    known_hashes = set()
    for row in known_paths:
        try:
            known_hashes.add(hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest())
        except OSError:
            continue
    if digests & known_hashes:
        raise HTTPException(409, "A submitted image is already stored as a face sample.")

    profile = artifact["feature_profile"]
    extracted = []
    for slot, filename, raw, digest in raw_files:
        try:
            vector, quality = extract_features("face", raw, profile)
        except Exception as exc:
            raise HTTPException(422, f"{slot} failed face preprocessing: {exc}")
        if vector.size != 8110 or not __import__("numpy").isfinite(vector).all():
            raise HTTPException(422, f"{slot} did not produce 8,110 finite improved_v2 features.")
        if not quality.get("detected") or quality.get("faces_detected", 0) < 1:
            raise HTTPException(422, f"{slot} has no detected face.")
        if quality.get("faces_detected") != 1:
            raise HTTPException(422, f"{slot} has ambiguous face detections; submit an image with one detected face.")
        extracted.append({
            "slot": slot, "filename": filename, "raw": raw, "sha256": digest,
            "feature": vector, "quality": quality,
        })

    references = [
        {
            "sample_id": f"pending-reference-{index + 1}",
            "session_id": "pending-enrollment",
            "feature": item["feature"],
            "sha256": item["sha256"],
        }
        for index, item in enumerate(extracted[:3])
    ]
    try:
        score_details, mean_score = score_gallery(
            artifact["model"], references, extracted[3]["feature"]
        )
    except Exception as exc:
        raise HTTPException(409, f"Active face model could not score the enrollment gallery: {exc}")
    threshold = float(artifact["threshold"])
    accepted = is_accepted_at_threshold(mean_score, threshold)
    decision = "ACCEPTED" if accepted else "REJECTED"
    result = {
        "user_id": user_id,
        "model_id": artifact["model_id"],
        "model_version": artifact["model_version"],
        "feature_profile": profile,
        "decision_protocol": "gallery_mean_v1",
        "aggregation_method": "mean",
        "gallery_size": len(references),
        "individual_reference_scores": score_details,
        "mean_score": mean_score,
        "threshold": threshold,
        "decision": decision,
        "accepted": accepted,
        "reason": (
            "The fourth image's mean score against the three reference images meets the active validation threshold."
            if accepted else
            "The fourth image's mean score against the three reference images is below the active validation threshold."
        ),
        "identity_claim_limit": (
            "This image-consistency check does not establish legal identity, liveness, or physical presence."
        ),
        "stored": False,
    }
    if not accepted:
        return result

    session_id = str(uuid4())
    batch_id = str(uuid4())
    stored_rows = []
    try:
        for item in extracted:
            sample_id = str(uuid4())
            destination = SAMPLE_DIR / f"{sample_id}.bin"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(item["raw"])
            role = "consistency_probe" if item["slot"] == "consistency_probe" else "reference"
            quality = dict(item["quality"])
            quality.update({
                "enrollment_role": role,
                "enrollment_batch_id": batch_id,
                "consistency_model_id": artifact["model_id"],
            })
            stored_rows.append((sample_id, item, role, quality, destination, session_id))
        with connect() as db:
            if db.execute(
                "SELECT 1 FROM samples WHERE user_id=? AND modality='face'", (user_id,)
            ).fetchone():
                raise HTTPException(409, "Face samples were added during enrollment; retry the consistency check.")
            for sample_id, item, role, quality, destination, current_session in stored_rows:
                db.execute(
                    "INSERT INTO samples VALUES(?,?,?,?,?,?,?)",
                    (sample_id, user_id, "face", current_session, now(),
                     str(destination), json.dumps(quality)),
                )
    except Exception:
        for _, _, _, _, destination, _ in stored_rows:
            destination.unlink(missing_ok=True)
        raise
    result.update({
        "stored": True,
        "stored_reference_sample_ids": [
            sample_id for sample_id, _, role, _, _, _ in stored_rows if role == "reference"
        ],
        "stored_consistency_probe_sample_id": next(
            sample_id for sample_id, _, role, _, _, _ in stored_rows if role == "consistency_probe"
        ),
        "consistency_probe_added_to_gallery": False,
        "sample_count": 4,
        "session_id": session_id,
    })
    return result

def feature_rows(modality, profile=DEFAULT_PROFILE, include_sample_id=False):
    with connect() as db: rows=db.execute("SELECT sample_id,user_id,session_id,path FROM samples WHERE modality=? ORDER BY sample_id",(modality,)).fetchall()
    out=[]
    for row in rows:
        try:
            raw=Path(row['path']).read_bytes()
            vector=extract_features(modality,raw,profile)[0]
            out.append((row['sample_id'],row['user_id'],row['session_id'],vector,hashlib.sha256(raw).hexdigest()))
        except Exception: continue
    return out

def fusion_rows(profile=DEFAULT_PROFILE, include_sample_id=False):
    """Pair face and voice only when participant and capture session both match."""
    with connect() as db:
        rows=db.execute("""SELECT f.sample_id face_id,v.sample_id voice_id,f.user_id,f.session_id,f.path face_path,v.path voice_path
          FROM samples f JOIN samples v ON f.user_id=v.user_id AND f.session_id=v.session_id
          WHERE f.modality='face' AND v.modality='voice'""").fetchall()
    out=[]
    for row in rows:
        try:
            face_raw=Path(row['face_path']).read_bytes(); voice_raw=Path(row['voice_path']).read_bytes()
            face,_=extract_features('face',face_raw,profile)
            voice,_=extract_features('voice',voice_raw,profile)
            fused=early_fusion(face,voice)
            key=f"{row['face_id']}:{row['voice_id']}"
            source_manifest={"face_sample_id":row['face_id'],"voice_sample_id":row['voice_id'],
                             "face_sha256":hashlib.sha256(face_raw).hexdigest(),
                             "voice_sha256":hashlib.sha256(voice_raw).hexdigest()}
            out.append((key,row['user_id'],row['session_id'],fused,source_manifest))
        except Exception: continue
    return out

@app.post("/api/train/{modality}")
def train_model(modality:str,algorithm:str="svm",profile:str=DEFAULT_PROFILE):
    if modality not in (*EXTRACTORS,"fusion"): raise HTTPException(404,"Unknown modality.")
    if algorithm not in ("svm","random_forest"): raise HTTPException(400,"Algorithm must be svm or random_forest.")
    if profile not in (DEFAULT_PROFILE,LEGACY_PROFILE,"face_hog_v2","face_lbp_v2","face_combined_v2"):
        raise HTTPException(400,"Unsupported feature profile.")
    try:
        rows=fusion_rows(profile) if modality=="fusion" else feature_rows(modality,profile)
        return train(modality,rows,algorithm,feature_profile=profile)
    except ValueError as e: raise HTTPException(422,str(e))

async def verify(modality:str,user_id:str=Form(...),algorithm:str=Form("svm"),
                 file:UploadFile=File(...),model_id:str|None=Form(None),
                 capture_source:str=Form("upload")):
    if modality not in EXTRACTORS: raise HTTPException(404,"Unknown modality.")
    if modality == "face":
        try:
            artifact = load_active_face_model()
        except FaceModelRegistryError as e:
            raise HTTPException(409, str(e))
        if algorithm != artifact.get("algorithm"):
            raise HTTPException(409, f"The active face model uses {artifact.get('algorithm')}; select the active model.")
        if model_id and model_id != artifact.get("model_id"):
            raise HTTPException(409, "Face verification only uses the active registered face model.")
    else:
        try: artifact=load_gallery_model(modality,algorithm,model_id)
        except ModelCompatibilityError as e: raise HTTPException(409,str(e))
        except LookupError as e: raise HTTPException(409,str(e))
    with connect() as db: rows=db.execute("SELECT sample_id,session_id,path,quality,captured_at FROM samples WHERE user_id=? AND modality=? ORDER BY captured_at,sample_id",(user_id,modality)).fetchall()
    if not rows: raise HTTPException(422,"No enrolled reference sample exists for this claimed identity and modality.")
    raw=await file.read(MAX_UPLOAD_BYTES+1)
    if len(raw)>MAX_UPLOAD_BYTES: raise HTTPException(413,"Upload exceeds the 12 MB limit.")
    profile=artifact.get("feature_profile",LEGACY_PROFILE)
    try: query,quality=extract_features(modality,raw,profile)
    except Exception as e: raise HTTPException(422,str(e))
    probe_hash=hashlib.sha256(raw).hexdigest()
    refs=[]; exact_file_reference_ids=[]
    seen_reference_hashes = set()
    for r in rows:
        if modality == "face":
            try:
                stored_quality = json.loads(r["quality"] or "{}")
            except (TypeError, json.JSONDecodeError):
                stored_quality = {}
            if stored_quality.get("enrollment_role") == "consistency_probe":
                continue
        try:
            reference_raw=Path(r['path']).read_bytes()
            reference_feature=extract_features(modality,reference_raw,profile)[0]
            reference_hash=hashlib.sha256(reference_raw).hexdigest()
            if modality == "face" and reference_hash in seen_reference_hashes:
                continue
            if modality == "face":
                if reference_feature.size != 8110 or not __import__("numpy").isfinite(reference_feature).all():
                    continue
                seen_reference_hashes.add(reference_hash)
            refs.append({"sample_id":r["sample_id"],"session_id":r["session_id"],
                         "feature":reference_feature,"sha256":reference_hash})
            if refs[-1]["sha256"]==probe_hash: exact_file_reference_ids.append(r["sample_id"])
        except Exception: pass
    if not refs: raise HTTPException(422,"No valid reference samples remain.")
    if modality == "face":
        if len(refs) < 3:
            raise HTTPException(422, f"Active face model requires three valid references; only {len(refs)} remain.")
        refs = refs[:3]
    model=artifact["model"]
    reference_score_details,score=score_gallery(model,refs,query)
    individual_scores=[item["score"] for item in reference_score_details]
    threshold=float(artifact["threshold"]); accepted=is_accepted_at_threshold(score, threshold)
    exact_file_reference_ids=exact_file_replay(probe_hash,refs)
    exact_replay=bool(exact_file_reference_ids)
    explanation=("Mean gallery score meets the gallery-calibrated threshold." if accepted
                 else "Mean gallery score is below the gallery-calibrated threshold.")
    if exact_replay: explanation += " Exact-file duplicate/replay detected; this does not establish liveness or physical identity."
    attempt_id=str(uuid4()); created=now()
    voice_session_token = None
    voice_session_expires = None
    with connect() as db:
        db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?)",(attempt_id,user_id,modality,algorithm,int(accepted),score,threshold,created,explanation))
        # The claimed ID has already been checked against this user's gallery.
        if modality == "face" and accepted:
            voice_session_token, voice_session_expires = issue_voice_session(db, user_id, "accepted_face_verification")
    return {"attempt_id":attempt_id,"claimed_user_id":user_id,"modality":modality,"model":algorithm,
            "model_id":artifact.get("model_id",model_id),"model_version":artifact.get("model_version"),
            "model_name":artifact.get("registry_metadata",{}).get("descriptor"),
            "feature_profile":profile,"model_compatibility":DECISION_PROTOCOL,
            "model_status":artifact.get("registry_status","candidate"),"calibration_valid":True,
            "decision_protocol":DECISION_PROTOCOL,"aggregation_method":"mean",
            "valid_reference_count":len(refs),"gallery_size":len(refs),
            "reference_sample_ids":[r["sample_id"] for r in refs],
            "reference_scores":reference_score_details,
            "individual_reference_scores":reference_score_details,
            "aggregate_score":score,"mean_score":score,"score":score,"threshold":threshold,
            "accepted":accepted,"decision":"ACCEPTED" if accepted else "REJECTED",
            "capture_source":capture_source if modality == "face" else None,
            "reason":explanation,
            "voice_session_token":voice_session_token,"voice_session_expires_at":voice_session_expires,
            "training_dataset":artifact.get("registry_metadata",{}).get("training_dataset"),
            "exact_file_replay":exact_replay,"exact_file_reference_ids":exact_file_reference_ids,
            "quality":quality,"explanation":explanation}

async def verify_fusion(user_id:str=Form(...),algorithm:str=Form("svm"),model_id:str|None=Form(None),
                        face_file:UploadFile=File(...),voice_file:UploadFile=File(...)):
    try: artifact=load_gallery_model("fusion",algorithm,model_id)
    except ModelCompatibilityError as e: raise HTTPException(409,str(e))
    except LookupError as e: raise HTTPException(409,str(e))
    with connect() as db:
        refs=db.execute("""SELECT f.sample_id face_id,v.sample_id voice_id,f.session_id,f.path face_path,v.path voice_path FROM samples f JOIN samples v
          ON f.user_id=v.user_id AND f.session_id=v.session_id
          WHERE f.user_id=? AND f.modality='face' AND v.modality='voice'""",(user_id,)).fetchall()
    if not refs: raise HTTPException(422,"No same-session face and voice reference pair exists for the claimed identity.")
    face_raw=await face_file.read(MAX_UPLOAD_BYTES+1); voice_raw=await voice_file.read(MAX_UPLOAD_BYTES+1)
    if len(face_raw)>MAX_UPLOAD_BYTES or len(voice_raw)>MAX_UPLOAD_BYTES: raise HTTPException(413,"Each upload is limited to 12 MB.")
    profile=artifact.get("feature_profile",LEGACY_PROFILE)
    try:
        face,qface=extract_features('face',face_raw,profile); voice,qvoice=extract_features('voice',voice_raw,profile)
    except Exception as e: raise HTTPException(422,str(e))
    query=early_fusion(face,voice); comparisons=[]; exact_ids=[]
    probe_pair_hash=hashlib.sha256(face_raw+b"\0"+voice_raw).hexdigest()
    for r in refs:
        try:
            face_ref_raw=Path(r['face_path']).read_bytes(); voice_ref_raw=Path(r['voice_path']).read_bytes()
            a,_=extract_features('face',face_ref_raw,profile); b,_=extract_features('voice',voice_ref_raw,profile)
            ref_feature=early_fusion(a,b)
            comparisons.append({"sample_id":f"{r['face_id']}:{r['voice_id']}","session_id":r["session_id"],
                                "feature":ref_feature,"sha256":hashlib.sha256(face_ref_raw+b"\0"+voice_ref_raw).hexdigest()})
        except Exception: continue
    if not comparisons: raise HTTPException(422,"No valid same-session reference pair remains.")
    reference_score_details,score=score_gallery(artifact["model"],comparisons,query)
    threshold=float(artifact["threshold"]); accepted=score>=threshold
    exact_ids=exact_file_replay(probe_pair_hash,comparisons)
    attempt_id=str(uuid4()); created=now()
    explanation="Mean gallery score meets the gallery-calibrated threshold." if accepted else "Mean gallery score is below the gallery-calibrated threshold."
    if exact_ids: explanation += " Exact-file duplicate/replay detected; this does not establish liveness or physical identity."
    with connect() as db: db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?)",(attempt_id,user_id,'fusion',algorithm,int(accepted),score,threshold,created,explanation))
    return {"attempt_id":attempt_id,"claimed_user_id":user_id,"modality":"face+voice early fusion","model":algorithm,
            "model_id":artifact.get("model_id",model_id),"model_compatibility":DECISION_PROTOCOL,
            "model_status":"candidate","calibration_valid":True,
            "decision_protocol":DECISION_PROTOCOL,"aggregation_method":"mean","valid_reference_count":len(comparisons),
            "reference_sample_ids":[c["sample_id"] for c in comparisons],
            "reference_scores":reference_score_details,
            "aggregate_score":score,"score":score,"threshold":threshold,"accepted":accepted,
            "exact_file_replay":bool(exact_ids),"exact_file_reference_ids":exact_ids,
            "quality":{"face":qface,"voice":qvoice},
            "fusion":"L2-normalized face vector concatenated with L2-normalized voice vector before pair classification","explanation":explanation}

@app.get("/api/dashboard")
def dashboard():
    with connect() as db:
        users_count=db.execute("SELECT COUNT(*) FROM participants").fetchone()[0]
        samples=db.execute("SELECT modality,COUNT(*) n FROM samples GROUP BY modality").fetchall()
        attempts=db.execute("SELECT COUNT(*) n,SUM(accepted) ok FROM attempts").fetchone()
        recent=db.execute("SELECT attempt_id,user_id,modality,accepted,score,created_at FROM attempts ORDER BY created_at DESC LIMIT 8").fetchall()
    return {"users":users_count,"samples":sum(r['n'] for r in samples),"sample_distribution":{r['modality']:r['n'] for r in samples},"attempts":attempts['n'] or 0,"successful":attempts['ok'] or 0,"failed":(attempts['n'] or 0)-(attempts['ok'] or 0),"models_trained":[],"recent":[dict(r) for r in recent],"metrics":None,"metrics_note":"FAR, FRR and EER are available after training a modality model. No biometric results are fabricated."}

@app.get("/api/models")
def models():
    ordinary = list_model_artifacts()
    try:
        face_models = list_face_models()["models"]
    except FaceModelRegistryError:
        face_models = []
    for item in face_models:
        ordinary.append({
            "model_id": item["model_id"],
            "modality": "face",
            "algorithm": item.get("algorithm"),
            "feature_profile": item.get("feature_profile"),
            "decision_protocol": item.get("decision_protocol"),
            "aggregation_method": item.get("aggregation_method"),
            "threshold": item.get("threshold"),
            "experiment_id": item.get("experiment_run_id"),
            "artifact_status": item.get("status", "Candidate").lower(),
            "model_version": item.get("model_version"),
        })
    return ordinary

@app.get("/api/models/face/registry")
def face_model_registry():
    try: return list_face_models()
    except FaceModelRegistryError as exc: raise HTTPException(409, str(exc))

@app.post("/api/models/face/activate")
def activate_face_model_endpoint(data: ModelActivationIn):
    try:
        registry = activate_face_model(data.model_id)
        return {"activated": True, **registry, "models": list_face_models()["models"]}
    except FaceModelRegistryError as exc:
        raise HTTPException(409, str(exc))

@app.post("/api/models/face/rollback")
def rollback_face_model_endpoint(data: ModelActivationIn | None = None):
    try:
        registry = rollback_face_model(data.model_id if data else None)
        return {"rolled_back": True, **registry, "models": list_face_models()["models"]}
    except FaceModelRegistryError as exc:
        raise HTTPException(409, str(exc))

@app.post("/api/models/face/threshold")
def set_active_face_threshold(data: ModelThresholdIn):
    try:
        updated = update_active_face_threshold(data.threshold)
        return {"updated": True, **updated}
    except FaceModelRegistryError as exc:
        raise HTTPException(409, str(exc))

@app.post("/api/models/face/threshold/rollback")
def restore_active_face_threshold():
    try:
        restored = rollback_active_face_threshold()
        return {"rolled_back": True, **restored}
    except FaceModelRegistryError as exc:
        raise HTTPException(409, str(exc))

@app.get("/api/models/orl-comparison")
def orl_model_comparison():
    try:
        results = json.loads(ORL_COMPARISON_PATH.read_text(encoding="utf-8"))
        metadata_path = ORL_COMPARISON_PATH.with_name("run_metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else None
        return {"selected_candidate": ORL_MODEL_ID, "selected_experiment": "combined_svm",
                "results": results, "run_metadata": metadata}
    except FileNotFoundError: raise HTTPException(404, "Saved ORL experiment comparison is unavailable.")
    except (OSError, json.JSONDecodeError) as exc: raise HTTPException(500, f"Saved ORL comparison is unreadable: {exc}")

@app.get("/api/models/lfw-comparison")
def lfw_model_comparison():
    """Read the immutable original LFW experiment comparison for the Model Lab."""
    try:
        results = json.loads(LFW_COMPARISON_PATH.read_text(encoding="utf-8"))
        return {"selected_candidate": "lfw_face_combined_svm",
                "selected_experiment": results.get("backend_compatible_candidate", "combined_svm"),
                "selection_note": "Original LFW Combined HOG+LBP SVM; saved validation selection.",
                "results": results}
    except FileNotFoundError: raise HTTPException(404, "Saved LFW experiment comparison is unavailable.")
    except (OSError, json.JSONDecodeError) as exc: raise HTTPException(500, f"Saved LFW comparison is unreadable: {exc}")

@app.get("/api/dataset/audit")
def dataset_audit_report():
    """Read-only quality/integrity scan; flagged files are never modified."""
    with connect() as db:
        people=[dict(r) for r in db.execute("SELECT user_id FROM participants ORDER BY user_id").fetchall()]
        samples=[dict(r) for r in db.execute("SELECT sample_id,user_id,modality,session_id,path,quality FROM samples ORDER BY sample_id").fetchall()]
    return audit_dataset(people,samples,SAMPLE_DIR)

@app.post("/api/preprocess/{modality}")
async def preprocess_sample(modality:str,profile:str=DEFAULT_PROFILE,file:UploadFile=File(...)):
    if modality not in EXTRACTORS: raise HTTPException(404,"Unknown modality.")
    raw=await file.read(MAX_UPLOAD_BYTES+1)
    if len(raw)>MAX_UPLOAD_BYTES: raise HTTPException(413,"Upload exceeds the 12 MB limit.")
    try: return preprocessing_preview(modality,raw,profile)
    except (ValueError,RuntimeError) as e: raise HTTPException(422,str(e))

@app.post("/api/face/detect")
async def detect_camera_face(file:UploadFile=File(...)):
    """Lightweight actual face detection for camera scan gating; never authenticates."""
    raw=await file.read(MAX_UPLOAD_BYTES+1)
    if len(raw)>MAX_UPLOAD_BYTES: raise HTTPException(413,"Camera frame exceeds the 12 MB limit.")
    try: return detect_face_regions(raw)
    except (ValueError,RuntimeError) as e: raise HTTPException(422,str(e))

@app.post("/api/experiments/{modality}")
def compare_preprocessing(modality:str):
    if modality not in (*EXTRACTORS,"fusion"): raise HTTPException(404,"Unknown modality.")
    profiles={
        "face":[LEGACY_PROFILE,"face_hog_v2","face_lbp_v2","face_combined_v2"],
        "voice":[LEGACY_PROFILE,DEFAULT_PROFILE],
        "fingerprint":[LEGACY_PROFILE,DEFAULT_PROFILE],
        "fusion":[LEGACY_PROFILE,DEFAULT_PROFILE],
    }[modality]
    try:
        rows={p:(fusion_rows(p,include_sample_id=True) if modality=="fusion"
                 else feature_rows(modality,p,include_sample_id=True)) for p in profiles}
        return compare_feature_profiles(modality,rows)
    except ValueError as e: raise HTTPException(422,str(e))

async def hierarchical(user_id:str=Form(...),face:UploadFile=File(...),voice:UploadFile=File(...),face_algorithm:str=Form("svm"),voice_algorithm:str=Form("svm"),fingerprint_required:bool=Form(False),fingerprint:UploadFile|None=File(None)):
    # Strict AND policy: an absent model, failed factor, or missing required sample never authorizes.
    face_result=await verify("face",user_id,face_algorithm,face)
    if not face_result["accepted"]: return {"accepted":False,"policy":"face AND voice"+(" AND fingerprint" if fingerprint_required else ""),"stages":[{"modality":"face","status":"failed","result":face_result},{"modality":"voice","status":"pending","reason":"Face rejected; sequential policy stopped."},{"modality":"fingerprint","status":"pending" if fingerprint_required else "skipped","reason":"Policy does not require this factor."}]}
    voice_result=await verify("voice",user_id,voice_algorithm,voice)
    stages=[{"modality":"face","status":"passed","result":face_result},{"modality":"voice","status":"passed" if voice_result["accepted"] else "failed","result":voice_result}]
    policy="face AND voice"+(" AND fingerprint" if fingerprint_required else "")
    if not voice_result["accepted"]:
        stages.append({"modality":"fingerprint","status":"pending" if fingerprint_required else "skipped","reason":"Voice rejected; sequential policy stopped." if fingerprint_required else "Policy does not require this factor."})
        return {"accepted":False,"policy":policy,"stages":stages}
    if fingerprint_required:
        if fingerprint is None:
            stages.append({"modality":"fingerprint","status":"failed","reason":"Fingerprint is required by policy but no sample was submitted."})
            return {"accepted":False,"policy":policy,"stages":stages}
        try:
            fingerprint_result=await verify("fingerprint",user_id,"svm",fingerprint)
            stages.append({"modality":"fingerprint","status":"passed" if fingerprint_result["accepted"] else "failed","result":fingerprint_result})
            return {"accepted":bool(fingerprint_result["accepted"]),"policy":policy,"stages":stages}
        except HTTPException as e:
            stages.append({"modality":"fingerprint","status":"failed","reason":e.detail})
            return {"accepted":False,"policy":policy,"stages":stages}
    stages.append({"modality":"fingerprint","status":"skipped","reason":"Policy explicitly permits two-factor verification."})
    return {"accepted":True,"policy":policy,"stages":stages}

# Register fixed paths before the modality parameter route to avoid route shadowing.
app.add_api_route("/api/verify/fusion",verify_fusion,methods=["POST"])
app.add_api_route("/api/verify/hierarchical",hierarchical,methods=["POST"])
app.add_api_route("/api/verify/{modality}",verify,methods=["POST"])

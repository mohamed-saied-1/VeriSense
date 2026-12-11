from __future__ import annotations

import hashlib

import joblib
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from sqlalchemy import func
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...database import get_db
from ...models import CommandSample, Participant, Sample, VerificationAttempt, new_id
from ...security import require_admin, resolve_session
from ...services.command_recognition import (DEFAULT_VOCABULARY, MIN_COMMAND_SPEECH_S, CommandModelError, extract_command_features,
                                             recognize, train_command_model)
from ...services.dataset import load_features, save_features
from ...services.voice import AudioDecodeError, load_audio, preprocess_audio
from ...utils.uploads import read_upload

router = APIRouter(prefix="/api/commands", tags=["speech commands"])
ACTION_DESCRIPTIONS = {"DASHBOARD": "Open the dashboard", "REPORTS": "Show the aggregate verification report",
                       "HELP": "List available commands", "LOCK": "End the verification session"}


def _model_path():
    p = get_settings().artifacts_dir / "commands"
    p.mkdir(parents=True, exist_ok=True)
    return p / "model.joblib"


def execute_action(db: Session, command: str, session_row) -> dict:
    """Closed set of predefined application actions. Nothing here touches the OS, a shell or arbitrary code."""
    if command == "DASHBOARD":
        return {"action": "navigate", "route": "/dashboard"}
    if command == "REPORTS":
        total = db.query(VerificationAttempt).filter(VerificationAttempt.mode != "command").count()
        ok = db.query(VerificationAttempt).filter(VerificationAttempt.mode != "command", VerificationAttempt.verdict.is_(True)).count()
        return {"action": "show_report", "verification_attempts": total, "accepted": ok, "rejected": total - ok,
                "participants": db.query(Participant).count(), "samples": db.query(Sample).count()}
    if command == "HELP":
        return {"action": "show_help", "commands": ACTION_DESCRIPTIONS}
    if command == "LOCK":
        session_row.revoked = True
        db.commit()
        return {"action": "lock", "message": "Session ended."}
    raise HTTPException(500, "No predefined action for this command.")


@router.get("/vocabulary")
def vocabulary():
    return {"commands": DEFAULT_VOCABULARY, "actions": ACTION_DESCRIPTIONS}


@router.post("/samples", status_code=201)
async def add_command_sample(label: str = Form(...), participant_id: str | None = Form(None), file: UploadFile = File(...),
                             db: Session = Depends(get_db)):
    label = label.strip().upper()
    if label not in ACTION_DESCRIPTIONS:
        raise HTTPException(422, f"Command must be one of {sorted(ACTION_DESCRIPTIONS)}; arbitrary commands are not supported.")
    data = await read_upload(file)
    try:
        y, sr = load_audio(data)
    except AudioDecodeError as exc:
        raise HTTPException(422, {"code": "undecodable_file", "message": str(exc)})
    y2, q = preprocess_audio(y, sr, min_speech_s=MIN_COMMAND_SPEECH_S)
    if y2 is None:
        raise HTTPException(422, {"code": "quality_check_failed", "reasons": q.reasons, "quality": q.to_dict()})
    feats = extract_command_features(y2)
    h = hashlib.sha256(feats.tobytes()).hexdigest()
    if db.query(CommandSample).filter_by(label=label, content_hash=h).first():
        raise HTTPException(409, "This exact recording is already enrolled for this command.")
    sid = new_id()
    db.add(CommandSample(id=sid, label=label, participant_id=participant_id, content_hash=h,
                         feature_file=save_features("commands", sid, {"x": feats})))
    db.commit()
    return {"sample_id": sid, "label": label, "quality": q.to_dict()}


@router.get("/status")
def status(db: Session = Depends(get_db)):
    rows = db.query(CommandSample.label, func.count()).group_by(CommandSample.label).all()
    path = _model_path()
    info = joblib.load(path)["info"] if path.is_file() else None
    return {"samples_per_command": dict(rows), "trained": path.is_file(), "model": info}


@router.post("/train")
def train(db: Session = Depends(get_db)):
    rows = db.query(CommandSample).all()
    if not rows:
        raise HTTPException(409, "No command recordings enrolled yet.")
    import numpy as np
    X = np.stack([load_features(r.feature_file)["x"] for r in rows])
    try:
        pipe, info = train_command_model(X, np.array([r.label for r in rows]))
    except CommandModelError as exc:
        raise HTTPException(409, str(exc))
    joblib.dump({"pipe": pipe, "info": info}, _model_path())
    return info


@router.post("/execute")
async def execute(file: UploadFile = File(...), x_session_token: str | None = Header(default=None), db: Session = Depends(get_db)):
    sess = resolve_session(db, x_session_token)                      # 401 for missing / invalid / expired / revoked
    user = db.get(Participant, sess.participant_id)
    if user is None:
        raise HTTPException(401, "Session owner no longer exists.")
    path = _model_path()
    if not path.is_file():
        raise HTTPException(409, {"code": "model_not_trained", "message": "The command model has not been trained yet."})
    data = await read_upload(file)
    try:
        y, sr = load_audio(data)
    except AudioDecodeError as exc:
        raise HTTPException(422, {"code": "undecodable_file", "message": str(exc)})
    y2, q = preprocess_audio(y, sr, min_speech_s=MIN_COMMAND_SPEECH_S)
    base = {"user": {"id": user.id, "display_name": user.display_name}, "session_expires_at": sess.expires_at}

    def log(outcome: str, cmd: str):
        db.add(VerificationAttempt(mode="command", claimed_user=user.id, verdict=outcome == "executed", detail={"command": cmd, "outcome": outcome}))
        db.commit()

    if y2 is None:
        log("rejected_audio", "-")
        return {**base, "outcome": "rejected_audio", "executed": False, "recognized": None, "confidence": 0.0, "permitted": None,
                "result": None, "reason": f"Audio rejected by quality checks: {', '.join(q.reasons)}."}
    rec = recognize(joblib.load(path)["pipe"], extract_command_features(y2))
    if rec["command"] == "UNKNOWN":
        log("unknown_command", "UNKNOWN")
        return {**base, "outcome": "unknown_command", "executed": False, "recognized": None, "confidence": rec["confidence"], "permitted": None,
                "result": None, "scores": rec["scores"], "reason": "The utterance is not in the command vocabulary (confidence below the acceptance threshold)."}
    cmd = rec["command"]
    if cmd not in set(user.permissions):
        log("denied", cmd)
        return {**base, "outcome": "denied", "executed": False, "recognized": cmd, "confidence": rec["confidence"], "permitted": False,
                "result": None, "scores": rec["scores"], "reason": f"{user.display_name} is not permitted to run {cmd}."}
    result = execute_action(db, cmd, sess)
    log("executed", cmd)
    return {**base, "outcome": "executed", "executed": True, "recognized": cmd, "confidence": rec["confidence"], "permitted": True,
            "result": result, "scores": rec["scores"], "reason": "Command recognised, permission granted, predefined action executed."}


@router.delete("/samples/{sample_id}", status_code=204, dependencies=[Depends(require_admin)])
def delete_command_sample(sample_id: str, db: Session = Depends(get_db)):
    r = db.get(CommandSample, sample_id)
    if r is None:
        raise HTTPException(404, "Not found.")
    db.delete(r); db.commit()

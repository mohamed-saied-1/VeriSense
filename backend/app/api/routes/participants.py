from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ...database import get_db
from ...models import CaptureSession, Participant, Sample, new_id
from ...schemas import ParticipantCreate, ParticipantOut, PolicyUpdate
from ...security import require_admin
from ...services.dataset import (MODALITIES, SUGGESTED_SESSIONS, SUGGESTED_TARGETS, UploadError, content_hash, delete_sample_files,
                                 get_setting, private_root, process_upload, save_features)
from ...utils.uploads import read_upload

router = APIRouter(prefix="/api", tags=["participants & enrollment"])
VALID_COMMANDS = {"DASHBOARD", "REPORTS", "HELP", "LOCK"}


def get_participant(db: Session, pid: str) -> Participant:
    p = db.get(Participant, pid)
    if p is None:
        raise HTTPException(404, "Participant not found.")
    return p


def counts(db: Session, pid: str) -> dict[str, int]:
    rows = db.query(Sample.modality, func.count()).filter_by(participant_id=pid).group_by(Sample.modality).all()
    d = {m: 0 for m in MODALITIES}
    d.update(dict(rows))
    return d


def participant_out(db: Session, p: Participant) -> ParticipantOut:
    return ParticipantOut(id=p.id, display_name=p.display_name, created_at=p.created_at, consent_at=p.consent_at,
                          permissions=list(p.permissions), fingerprint_required=p.fingerprint_required,
                          sample_counts=counts(db, p.id), sessions=db.query(CaptureSession).filter_by(participant_id=p.id).count())


@router.post("/participants", response_model=ParticipantOut, status_code=201)
def create_participant(body: ParticipantCreate, db: Session = Depends(get_db)):
    if not body.consent:
        raise HTTPException(400, "Explicit informed consent is required before any biometric data can be collected.")
    p = Participant(display_name=body.display_name.strip())
    db.add(p); db.commit()
    return participant_out(db, p)


@router.get("/participants", response_model=list[ParticipantOut])
def list_participants(db: Session = Depends(get_db)):
    return [participant_out(db, p) for p in db.query(Participant).order_by(Participant.created_at).all()]


@router.get("/participants/{pid}", response_model=ParticipantOut)
def read_participant(pid: str, db: Session = Depends(get_db)):
    return participant_out(db, get_participant(db, pid))


@router.delete("/participants/{pid}", status_code=204, dependencies=[Depends(require_admin)])
def delete_participant(pid: str, db: Session = Depends(get_db)):
    p = get_participant(db, pid)
    for s in list(p.samples):
        delete_sample_files(s)
    shutil.rmtree(private_root() / pid, ignore_errors=True)
    db.delete(p); db.commit()


@router.put("/participants/{pid}/policy", response_model=ParticipantOut, dependencies=[Depends(require_admin)])
def update_policy(pid: str, body: PolicyUpdate, db: Session = Depends(get_db)):
    p = get_participant(db, pid)
    if body.permissions is not None:
        bad = {c.upper() for c in body.permissions} - VALID_COMMANDS
        if bad:
            raise HTTPException(422, f"Unknown commands: {sorted(bad)}. Valid: {sorted(VALID_COMMANDS)}")
        p.permissions = sorted({c.upper() for c in body.permissions})
    if body.fingerprint_required is not None:
        p.fingerprint_required = body.fingerprint_required
    db.commit()
    return participant_out(db, p)


@router.post("/participants/{pid}/sessions", status_code=201)
def new_session(pid: str, db: Session = Depends(get_db)):
    p = get_participant(db, pid)
    n = db.query(CaptureSession).filter_by(participant_id=p.id).count()
    s = CaptureSession(participant_id=p.id, index=n + 1)
    db.add(s); db.commit()
    return {"session_id": s.id, "label": s.label, "started_at": s.started_at}


@router.post("/participants/{pid}/samples/{modality}", status_code=201)
async def upload_sample(pid: str, modality: str, file: UploadFile = File(...), session_id: int | None = Form(None),
                        db: Session = Depends(get_db)):
    if modality not in MODALITIES:
        raise HTTPException(404, f"Unknown modality '{modality}'.")
    p = get_participant(db, pid)
    data = await read_upload(file)
    try:
        proc = process_upload(modality, data)
    except UploadError as exc:
        raise HTTPException(422, {"code": "undecodable_file", "message": str(exc)})
    if not proc.ok:
        raise HTTPException(422, {"code": "quality_check_failed", "message": "Sample rejected by quality checks and not stored.",
                                  "reasons": proc.quality.get("reasons", []), "quality": proc.quality})
    if session_id is not None:
        sess = db.get(CaptureSession, session_id)
        if sess is None or sess.participant_id != p.id:
            raise HTTPException(404, "Capture session not found for this participant.")
    else:
        sess = db.query(CaptureSession).filter_by(participant_id=p.id).order_by(CaptureSession.index.desc()).first()
        if sess is None:
            sess = CaptureSession(participant_id=p.id, index=1)
            db.add(sess); db.commit()
    h = content_hash(proc.arrays)
    if db.query(Sample).filter_by(participant_id=p.id, modality=modality, content_hash=h).first():
        raise HTTPException(409, "This exact sample is already enrolled (duplicates would leak between train and test).")
    sid = new_id()
    feature_file = save_features(p.id, sid, proc.arrays)
    raw_file = None
    if get_setting(db, "retain_raw_samples", False):
        raw_file = f"{p.id}/{sid}.bin"
        (private_root() / raw_file).write_bytes(data)
    try:
        db.add(Sample(id=sid, participant_id=p.id, session_id=sess.id, modality=modality, quality=proc.quality, content_hash=h,
                      feature_file=feature_file, raw_file=raw_file))
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "This exact sample is already enrolled.")
    box = [int(v) for v in proc.boxes] if proc.boxes else None
    return {"sample_id": sid, "modality": modality, "session_id": sess.id, "session_label": sess.label,
            "quality": proc.quality, "face_box": box if modality == "face" else None,
            "retained_raw": raw_file is not None}


@router.get("/participants/{pid}/samples")
def list_samples(pid: str, db: Session = Depends(get_db)):
    get_participant(db, pid)
    rows = db.query(Sample).filter_by(participant_id=pid).order_by(Sample.created_at).all()
    return [{"sample_id": s.id, "modality": s.modality, "session_label": s.session.label, "created_at": s.created_at,
             "quality": s.quality} for s in rows]


@router.delete("/samples/{sample_id}", status_code=204, dependencies=[Depends(require_admin)])
def delete_sample(sample_id: str, db: Session = Depends(get_db)):
    s = db.get(Sample, sample_id)
    if s is None:
        raise HTTPException(404, "Sample not found.")
    delete_sample_files(s)
    db.delete(s); db.commit()


@router.get("/participants/{pid}/enrollment")
def enrollment_status(pid: str, db: Session = Depends(get_db)):
    return enrollment_for(db, get_participant(db, pid))


def enrollment_for(db: Session, p: Participant) -> dict:
    c = counts(db, p.id)
    sessions = db.query(CaptureSession).filter_by(participant_id=p.id).count()
    per = {m: {"count": c[m], "suggested_target": SUGGESTED_TARGETS[m], "progress": min(1.0, c[m] / SUGGESTED_TARGETS[m])} for m in MODALITIES}
    required = ["face", "voice"] + (["fingerprint"] if p.fingerprint_required else [])
    return {"participant_id": p.id, "modalities": per, "sessions": sessions, "suggested_sessions": SUGGESTED_SESSIONS,
            "missing_modalities": [m for m in MODALITIES if c[m] == 0],
            "completeness": round(sum(per[m]["progress"] for m in required) / len(required), 3),
            "ready_for_evaluation": sessions >= SUGGESTED_SESSIONS and all(c[m] > 0 for m in required),
            "note": "Targets are suggestions, not requirements. Session-aware evaluation needs at least 3 capture sessions per participant."}

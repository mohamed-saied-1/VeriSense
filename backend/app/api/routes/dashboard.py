from __future__ import annotations

import csv
import io
import json
import shutil

import numpy as np
from fastapi import APIRouter, Depends
from fastapi.responses import Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...database import get_db
from ...models import CaptureSession, Participant, Sample, VerificationAttempt
from ...schemas import SettingsUpdate
from ...security import require_admin
from ...services.dataset import MODALITIES, SUGGESTED_SESSIONS, SUGGESTED_TARGETS, get_setting, private_root, set_setting
from ...services.runs import load_index, models_dir
from .participants import counts, enrollment_for

router = APIRouter(prefix="/api", tags=["dashboard, dataset & settings"])


@router.get("/health")
def health():
    return {"status": "ok", "deep_learning": False}


@router.get("/dashboard")
def dashboard(db: Session = Depends(get_db)):
    att = db.query(VerificationAttempt).filter(VerificationAttempt.mode != "command")
    total, ok = att.count(), att.filter(VerificationAttempt.verdict.is_(True)).count()
    dist = dict(db.query(Sample.modality, func.count()).group_by(Sample.modality).all())
    recent = db.query(VerificationAttempt).order_by(VerificationAttempt.id.desc()).limit(10).all()
    idx = load_index()
    evaluated = [r for r in idx.values() if r.get("status") == "evaluated"]
    return {
        "participants": db.query(Participant).count(),
        "samples": sum(dist.values()),
        "modality_distribution": {m: dist.get(m, 0) for m in MODALITIES},
        "verification_attempts": total, "successful": ok, "failed": total - ok,
        "models": {"trained": len(list(models_dir().glob("*.joblib"))), "evaluated_experiments": len(evaluated)},
        "latest_experiments": [{"key": r["key"], "name": r.get("name"), "classifier": r.get("classifier"), "far": r["test"]["far"], "frr": r["test"]["frr"],
                                "eer": r["test"]["eer_informational"], "auc": r["test"]["auc"], "evaluated_at": r.get("evaluated_at")}
                               for r in sorted(evaluated, key=lambda r: -r.get("evaluated_at", 0))[:8]],
        "recent_activity": [{"id": a.id, "mode": a.mode, "claimed_user": a.claimed_user, "verdict": a.verdict, "created_at": a.created_at,
                             "processing_ms": a.processing_ms} for a in recent],
    }


@router.get("/dataset/stats")
def dataset_stats(db: Session = Depends(get_db)):
    people = db.query(Participant).all()
    per = []
    for p in people:
        e = enrollment_for(db, p)
        per.append({"participant_id": p.id, "display_name": p.display_name, "counts": {m: e["modalities"][m]["count"] for m in MODALITIES},
                    "sessions": e["sessions"], "missing_modalities": e["missing_modalities"], "completeness": e["completeness"],
                    "ready_for_evaluation": e["ready_for_evaluation"]})
    quality = {}
    for mod, field in (("face", "sharpness"), ("voice", "snr_db"), ("fingerprint", "mean_coherence")):
        vals = [s.quality.get(field) for s in db.query(Sample).filter_by(modality=mod).all() if s.quality.get(field) is not None]
        quality[mod] = {"metric": field, "mean": float(np.mean(vals)) if vals else None, "n": len(vals)}
    totals = {m: sum(x["counts"][m] for x in per) for m in MODALITIES}
    return {"participants": len(people), "totals": totals, "per_participant": per, "quality": quality,
            "capture_sessions": db.query(CaptureSession).count(), "suggested_targets": SUGGESTED_TARGETS, "suggested_sessions": SUGGESTED_SESSIONS,
            "participants_missing_a_modality": sum(1 for x in per if x["missing_modalities"])}


@router.get("/dataset/manifest", dependencies=[Depends(require_admin)])
def manifest(format: str = "json", db: Session = Depends(get_db)):
    rows = [{"sample_id": s.id, "participant_id": s.participant_id, "display_name": s.participant.display_name, "modality": s.modality,
             "session": s.session.label, "captured_at": s.created_at.isoformat(), "quality_ok": True} for s in db.query(Sample).all()]
    if format == "csv":
        buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else ["sample_id"]); w.writeheader(); w.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv")
    return rows


@router.post("/dataset/export", dependencies=[Depends(require_admin)])
def export_dataset(db: Session = Depends(get_db)):
    """Organise stored templates into export/<participant>/<modality>/<session>/ with a manifest (paths stay server-side)."""
    root = get_settings().datasets_dir / "export"
    shutil.rmtree(root, ignore_errors=True)
    n = 0
    for s in db.query(Sample).all():
        d = root / s.participant_id / s.modality / s.session.label
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(private_root() / s.feature_file, d / f"{s.id}.npz")
        if s.raw_file:
            shutil.copy2(private_root() / s.raw_file, d / f"{s.id}.bin")
        n += 1
    (root / "manifest.json").write_text(json.dumps(manifest("json", db), indent=1)) if n else None
    return {"exported_samples": n, "layout": "export/<participant_id>/<modality>/<session>/<sample_id>.npz", "location": "server-side datasets/export"}


def current_settings(db: Session) -> dict:
    s = get_settings()
    return {"retain_raw_samples": get_setting(db, "retain_raw_samples", False),
            "command_auth_policy": get_setting(db, "command_auth_policy", "hierarchical"),
            "session_ttl_seconds": get_setting(db, "session_ttl_seconds", s.session_ttl_seconds),
            "threshold_overrides": get_setting(db, "threshold_overrides", {}),
            "max_upload_mb": s.max_upload_mb, "local_processing_only": True,
            "limitations": ["Not production-grade identity security: no liveness detection or anti-spoofing.",
                            "Still photos, replayed recordings and printed fingerprints are NOT reliably rejected.",
                            "Small team datasets cover few identities; results do not generalise to unseen people."]}


@router.get("/settings")
def read_settings(db: Session = Depends(get_db)):
    return current_settings(db)


@router.put("/settings", dependencies=[Depends(require_admin)])
def update_settings(body: SettingsUpdate, db: Session = Depends(get_db)):
    for k, v in body.model_dump(exclude_none=True).items():
        set_setting(db, k, v)
    return current_settings(db)


@router.get("/history")
def history(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(VerificationAttempt).order_by(VerificationAttempt.id.desc()).limit(min(limit, 500)).all()
    return [{"id": a.id, "created_at": a.created_at, "mode": a.mode, "claimed_user": a.claimed_user, "verdict": a.verdict,
             "processing_ms": a.processing_ms, "detail": a.detail} for a in rows]

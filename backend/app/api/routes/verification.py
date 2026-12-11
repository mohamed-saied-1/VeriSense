from __future__ import annotations

import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...database import get_db
from ...models import Participant, VerificationAttempt
from ...schemas import VerifyOut
from ...security import issue_session
from ...services.dataset import UploadError, get_setting
from ...services.training import ModelNotTrainedError
from ...services.verify import NotEnrolledError, verify_fusion, verify_hierarchical, verify_modality
from ...utils.uploads import read_upload

router = APIRouter(prefix="/api/verify", tags=["verification"])
CLF = Form("svm", pattern="^(svm|rf|knn)$")


def _participant(db: Session, pid: str) -> Participant:
    p = db.get(Participant, pid)
    if p is None:
        raise HTTPException(404, "Claimed identity is not an enrolled participant.")
    return p


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ModelNotTrainedError as exc:
        raise HTTPException(409, {"code": "model_not_trained", "message": f"Required model not trained: {exc}. Enrol samples and run training first."})
    except NotEnrolledError as exc:
        raise HTTPException(409, {"code": "not_enrolled", "message": str(exc)})
    except UploadError as exc:
        raise HTTPException(422, {"code": "undecodable_file", "message": str(exc)})


def _finish(db: Session, p: Participant, mode: str, stages: list[dict], accepted: bool, ms: float, explanation: str,
            method: str | None = None, policy: str | None = None) -> dict:
    db.add(VerificationAttempt(mode=mode, claimed_user=p.id, verdict=accepted, processing_ms=ms,
                               detail={"stages": [{k: s[k] for k in ("stage", "status", "score", "threshold", "model_key", "reasons")} for s in stages]}))
    db.commit()
    session = None
    allowed = get_setting(db, "command_auth_policy", "hierarchical")
    if accepted and method and allowed in (method, "either"):
        ttl = int(get_setting(db, "session_ttl_seconds", get_settings().session_ttl_seconds))
        token, row = issue_session(db, p.id, method, ttl)
        session = {"token": token, "expires_at": row.expires_at, "method": method, "ttl_seconds": ttl}
    main = stages[0] if len(stages) == 1 else None
    return {"claimed_user_id": p.id, "mode": mode, "accepted": accepted, "verdict": "accepted" if accepted else "rejected",
            "model_used": main["model_key"] if main else None, "score": main["score"] if main else None,
            "threshold": main["threshold"] if main else None, "quality": main["quality"] if main else None,
            "processing_ms": round(ms, 1), "explanation": explanation, "policy": policy, "stages": stages, "session": session}


async def _single(modality: str, claimed_user_id: str, classifier: str, file: UploadFile, db: Session) -> dict:
    p = _participant(db, claimed_user_id)
    data = await read_upload(file)
    t0 = time.perf_counter()
    st = _guard(verify_modality, db, p.id, modality, data, classifier)
    return _finish(db, p, modality, [st], st["status"] == "passed", (time.perf_counter() - t0) * 1000, st["explanation"])


@router.post("/face", response_model=VerifyOut)
async def verify_face(claimed_user_id: str = Form(...), classifier: str = CLF, file: UploadFile = File(...), db: Session = Depends(get_db)):
    return await _single("face", claimed_user_id, classifier, file, db)


@router.post("/voice", response_model=VerifyOut)
async def verify_voice(claimed_user_id: str = Form(...), classifier: str = CLF, file: UploadFile = File(...), db: Session = Depends(get_db)):
    return await _single("voice", claimed_user_id, classifier, file, db)


@router.post("/fingerprint", response_model=VerifyOut)
async def verify_fingerprint(claimed_user_id: str = Form(...), classifier: str = CLF, file: UploadFile = File(...), db: Session = Depends(get_db)):
    return await _single("fingerprint", claimed_user_id, classifier, file, db)


@router.post("/fusion", response_model=VerifyOut)
async def verify_early_fusion(claimed_user_id: str = Form(...), classifier: str = CLF, face: UploadFile = File(...),
                              voice: UploadFile = File(...), db: Session = Depends(get_db)):
    p = _participant(db, claimed_user_id)
    fb, vb = await read_upload(face), await read_upload(voice)
    t0 = time.perf_counter()
    st = _guard(verify_fusion, db, p.id, fb, vb, classifier)
    accepted = st["status"] == "passed"
    return _finish(db, p, "fusion", [st], accepted, (time.perf_counter() - t0) * 1000, st["explanation"], method="fusion")


@router.post("/hierarchical", response_model=VerifyOut)
async def verify_hier(claimed_user_id: str = Form(...), classifier: str = CLF, face: UploadFile | None = File(None),
                      voice: UploadFile | None = File(None), fingerprint: UploadFile | None = File(None), db: Session = Depends(get_db)):
    p = _participant(db, claimed_user_id)
    inputs = {"face": await read_upload(face) if face else None, "voice": await read_upload(voice) if voice else None,
              "fingerprint": await read_upload(fingerprint) if fingerprint else None}
    r = _guard(verify_hierarchical, db, p, inputs, classifier)
    failed = [s for s in r["stages"] if s["status"] == "failed"]
    expl = ("All required stages passed under the strict AND policy." if r["accepted"]
            else f"Rejected at the {failed[0]['stage']} stage: {failed[0]['explanation']}")
    return _finish(db, p, "hierarchical", r["stages"], r["accepted"], r["processing_ms"], expl, method="hierarchical", policy=r["policy"])

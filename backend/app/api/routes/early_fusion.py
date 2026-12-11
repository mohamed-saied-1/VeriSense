"""Research-only Face + ECAPA Early Fusion API, isolated from application auth/data."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ...services.fusion.early_fusion_service import EarlyFusionUnavailable, enroll, status, verify

router = APIRouter(prefix="/api/early-fusion", tags=["early-fusion-research"])
MAX_UPLOAD_BYTES = 12 * 1024 * 1024


async def _bytes(upload: UploadFile, field: str) -> bytes:
    raw = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(422, f"{field} is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{field} exceeds the 12 MiB upload limit")
    return raw


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, EarlyFusionUnavailable):
        return HTTPException(503, str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(422, str(exc))
    return HTTPException(500, "Early Fusion research request failed safely")


@router.get("/status")
def early_fusion_status():
    return status()


@router.post("/enroll")
async def early_fusion_enroll(
    consent: bool = Form(...),
    face_reference_1: UploadFile = File(...), voice_reference_1: UploadFile = File(...),
    face_reference_2: UploadFile = File(...), voice_reference_2: UploadFile = File(...),
    face_reference_3: UploadFile = File(...), voice_reference_3: UploadFile = File(...),
    face_reference_4: UploadFile = File(...), voice_reference_4: UploadFile = File(...),
):
    face_files = [face_reference_1, face_reference_2, face_reference_3, face_reference_4]
    voice_files = [voice_reference_1, voice_reference_2, voice_reference_3, voice_reference_4]
    faces, voices = [], []
    try:
        if not consent:
            raise HTTPException(422, "Explicit consent is required for this local research enrollment")
        for index, upload in enumerate(face_files, 1):
            faces.append(await _bytes(upload, f"face_reference_{index}"))
        for index, upload in enumerate(voice_files, 1):
            voices.append(await _bytes(upload, f"voice_reference_{index}"))
        return enroll(faces, voices, [upload.filename or "" for upload in face_files])
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc) from exc
    finally:
        for upload in [*face_files, *voice_files]:
            await upload.close()


@router.post("/verify")
async def early_fusion_verify(
    enrollment_session_id: str = Form(...), face_probe: UploadFile = File(...), voice_probe: UploadFile = File(...),
):
    try:
        face = await _bytes(face_probe, "face_probe")
        voice = await _bytes(voice_probe, "voice_probe")
        return verify(enrollment_session_id, face, voice, face_probe.filename)
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc) from exc
    finally:
        await face_probe.close()
        await voice_probe.close()

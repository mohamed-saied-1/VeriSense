"""Stateless analysis endpoints for the UI (live face box, fingerprint stage previews, voice feature info). Nothing is stored."""
from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from ...services.face import ImageDecodeError, decode_image, preprocess_face
from ...services.fingerprint import (FingerprintDecodeError, assess_quality, decode_fingerprint, extract_minutiae, preprocess_fingerprint)
from ...services.voice import AudioDecodeError, extract_voice_features, load_audio, preprocess_audio
from ...utils.uploads import read_upload

router = APIRouter(prefix="/api/analyze", tags=["analysis (stateless)"])


def _png_b64(img: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()


@router.post("/face")
async def analyze_face(file: UploadFile = File(...)):
    data = await read_upload(file)
    try:
        img = decode_image(data)
    except ImageDecodeError as exc:
        raise HTTPException(422, {"code": "undecodable_file", "message": str(exc)})
    r = preprocess_face(img)
    h, w = img.shape[:2]
    return {"face_found": r.face is not None, "face_box": list(map(int, r.box)) if r.box else None, "image_size": [w, h], "quality": r.quality.to_dict()}


@router.post("/fingerprint")
async def analyze_fingerprint(file: UploadFile = File(...)):
    data = await read_upload(file)
    try:
        st = preprocess_fingerprint(decode_fingerprint(data))
    except FingerprintDecodeError as exc:
        raise HTTPException(422, {"code": "undecodable_file", "message": str(exc)})
    m = extract_minutiae(st)
    g = st.gabor
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    gabor = np.clip((g - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    overlay = cv2.cvtColor(st.gray, cv2.COLOR_GRAY2BGR)
    overlay[st.skeleton] = (255, 212, 0)                       # skeleton (cyan-ish in BGR)
    for x, y, _, t, _ in m:
        cv2.circle(overlay, (int(x), int(y)), 5, (68, 68, 239) if t == 1 else (246, 92, 139), 1)   # ending red / bifurcation violet
    return {"quality": assess_quality(st, m).to_dict(), "ridge_period_px": round(st.ridge_period, 2),
            "images": {"original": _png_b64(st.gray), "enhanced": _png_b64(st.enhanced), "gabor": _png_b64(gabor),
                       "binary": _png_b64((st.binary * 255).astype(np.uint8)), "minutiae": _png_b64(overlay)},
            "minutiae": [{"x": int(x), "y": int(y), "type": "ending" if t == 1 else "bifurcation"} for x, y, _, t, _ in m],
            "n_endings": int((m[:, 3] == 1).sum()) if len(m) else 0, "n_bifurcations": int((m[:, 3] == 3).sum()) if len(m) else 0}


@router.post("/voice")
async def analyze_voice(file: UploadFile = File(...)):
    data = await read_upload(file)
    try:
        y, sr = load_audio(data)
    except AudioDecodeError as exc:
        raise HTTPException(422, {"code": "undecodable_file", "message": str(exc)})
    y2, q = preprocess_audio(y, sr)
    out = {"quality": q.to_dict(), "features": None}
    if y2 is not None:
        f = extract_voice_features(y2)
        out["features"] = {"dimension": int(len(f)), "mfcc_mean": f[:20].round(3).tolist(), "mfcc_std": f[20:40].round(3).tolist(),
                           "zcr_mean_std": f[40:42].round(4).tolist(), "rms_mean_std": f[42:44].round(4).tolist()}
    return out

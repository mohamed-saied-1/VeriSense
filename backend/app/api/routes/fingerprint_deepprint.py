"""Demo-only DeepPrint enrollment and verification routes."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ... import config
from ...sqlite_storage import connect
from ...services.fingerprint.deepprint.encoder import PREPROCESSING_VERSION
from ...services.fingerprint.deepprint.pair_features import build_pair_features
from ...services.fingerprint.deepprint.runtime import (
    FingerprintModelUnavailable,
    deployment_status,
    require_deployment,
)
from ...services.fingerprint.deepprint.template_builder import aggregate_references

router = APIRouter(prefix="/api/fingerprint/deepprint", tags=["DeepPrint fingerprint research"])
MAX_IMAGE_BYTES = 12 * 1024 * 1024
logger = logging.getLogger(__name__)


def _private_root() -> Path:
    return (Path(config.DATA_DIR) / "private_deepprint_galleries").resolve()


def _hash_user(user_id: str) -> str:
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()


def _read_image(upload: UploadFile) -> bytes:
    raw = upload.file.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail={"code": "IMAGE_TOO_LARGE", "message": "Each fingerprint image must be 12 MB or smaller."})
    if not raw:
        raise HTTPException(status_code=422, detail={"code": "INVALID_IMAGE", "message": "Uploaded fingerprint image is empty."})
    return raw


def _save_gallery(path: Path, references: np.ndarray, template: np.ndarray,
                  metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_bytes = np.frombuffer(json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz.tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            np.savez_compressed(stream, reference_embeddings=references.astype(np.float32),
                                mean_template=template.astype(np.float32), metadata=metadata_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _load_gallery(path_text: str, user_id: str, model_id: str, model_hash: str):
    root = _private_root()
    path = Path(path_text).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Private fingerprint gallery is missing or outside its protected storage area.")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"reference_embeddings", "mean_template", "metadata"}:
            raise ValueError("Private gallery contents do not match the feature-only storage schema.")
        references = np.asarray(archive["reference_embeddings"], dtype=np.float32)
        template = np.asarray(archive["mean_template"], dtype=np.float32)
        metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
    if references.shape != (4, 512) or template.shape != (512,):
        raise ValueError("Private gallery does not contain four 512-value references and one 512-value template.")
    if not np.isfinite(references).all() or not np.isfinite(template).all():
        raise ValueError("Private gallery contains non-finite embeddings.")
    if metadata.get("user_id") != user_id or metadata.get("model_id") != model_id or metadata.get("model_sha256") != model_hash:
        raise ValueError("Private gallery owner or model metadata does not match the active DeepPrint package.")
    return references, template, metadata


@router.get("/status")
def status():
    return deployment_status()


@router.get("/enrollment")
def enrollment_status(user_id: str):
    with connect() as db:
        participant = db.execute("SELECT user_id FROM participants WHERE user_id=?", (user_id,)).fetchone()
        if participant is None:
            raise HTTPException(status_code=404, detail={"code": "PARTICIPANT_NOT_FOUND", "message": "Select an existing participant."})
        gallery = db.execute("SELECT reference_count,status,aggregation_strategy,enrolled_at,model_id FROM deepprint_fingerprint_galleries WHERE user_id=?", (user_id,)).fetchone()
    return {"user_id": user_id, "enrolled": gallery is not None and gallery["status"] == "ready",
            "reference_count": int(gallery["reference_count"]) if gallery else 0,
            "mean_template_status": "READY" if gallery is not None and gallery["status"] == "ready" else "NOT_ENROLLED",
            "status": gallery["status"] if gallery else "not_enrolled",
            "aggregation_strategy": gallery["aggregation_strategy"] if gallery else None,
            "enrolled_at": gallery["enrolled_at"] if gallery else None,
            "model_id": gallery["model_id"] if gallery else None,
            "demo_mode": True}


@router.post("/enrollment")
async def enroll_fingerprint(
    user_id: str = Form(...), consent: bool = Form(...), replace_existing: bool = Form(False),
    reference_1: UploadFile = File(...), reference_2: UploadFile = File(...),
    reference_3: UploadFile = File(...), reference_4: UploadFile = File(...),
):
    if not consent:
        raise HTTPException(status_code=400, detail={"code": "CONSENT_REQUIRED", "message": "Explicit fingerprint research consent is required."})
    try:
        manifest, encoder, _classifier = require_deployment()
    except FingerprintModelUnavailable as exc:
        raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": str(exc)}) from exc
    uploads = (reference_1, reference_2, reference_3, reference_4)
    raw_files = [_read_image(upload) for upload in uploads]
    hashes = [hashlib.sha256(raw).hexdigest() for raw in raw_files]
    if len(set(hashes)) != 4:
        raise HTTPException(status_code=422, detail={"code": "DUPLICATE_REFERENCES", "message": "All four reference images must be distinct files."})
    try:
        vectors = np.stack([encoder.encode_bytes(raw) for raw in raw_files]).astype(np.float32)
        if vectors.shape != (4, 512) or not np.isfinite(vectors).all():
            raise ValueError("Expected four finite 512-value embeddings.")
        vector_hashes = [hashlib.sha256(vector.tobytes()).hexdigest() for vector in vectors]
        if len(set(vector_hashes)) != 4:
            raise HTTPException(status_code=422, detail={"code": "DUPLICATE_REFERENCES", "message": "The four images must produce four distinct feature vectors."})
        strategy = manifest["aggregation_strategy"]
        template = aggregate_references(vectors, strategy)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail={"code": "RECAPTURE_REQUIRED", "message": str(exc)}) from exc
    with connect() as db:
        participant = db.execute("SELECT user_id FROM participants WHERE user_id=?", (user_id,)).fetchone()
        if participant is None:
            raise HTTPException(status_code=404, detail={"code": "PARTICIPANT_NOT_FOUND", "message": "Select an existing participant."})
        existing = db.execute("SELECT private_path FROM deepprint_fingerprint_galleries WHERE user_id=?", (user_id,)).fetchone()
        if existing is not None and not replace_existing:
            raise HTTPException(status_code=409, detail={"code": "REPLACEMENT_CONFIRMATION_REQUIRED", "message": "A gallery already exists. Confirm replacement before enrolling new references."})
        now = datetime.now(timezone.utc).isoformat()
        relative = Path(_hash_user(user_id)) / f"{uuid4().hex}.npz"
        final_path = _private_root() / relative
        gallery_metadata = {"user_id": user_id, "model_id": manifest["model_id"],
                            "model_sha256": manifest["checkpoint_sha256"],
                            "svm_sha256": manifest["svm_sha256"],
                            "preprocessing_version": PREPROCESSING_VERSION,
                            "aggregation_strategy": strategy, "reference_count": 4,
                            "reference_sha256": hashes, "enrolled_at": now,
                            "mean_template_dimension": int(template.size)}
        try:
            _save_gallery(final_path, vectors, template, gallery_metadata)
            db.execute("""INSERT INTO deepprint_fingerprint_galleries
                (user_id,private_path,model_id,model_sha256,preprocessing_version,aggregation_strategy,
                 reference_count,threshold,enrolled_at,status)
                VALUES(?,?,?,?,?,?,?,?,?, 'ready')
                ON CONFLICT(user_id) DO UPDATE SET private_path=excluded.private_path,
                 model_id=excluded.model_id,model_sha256=excluded.model_sha256,
                 preprocessing_version=excluded.preprocessing_version,
                 aggregation_strategy=excluded.aggregation_strategy,reference_count=excluded.reference_count,
                 threshold=excluded.threshold,enrolled_at=excluded.enrolled_at,status='ready'""",
                       (user_id, str(relative), manifest["model_id"], manifest["checkpoint_sha256"],
                        PREPROCESSING_VERSION, strategy, 4, manifest["threshold"], now))
        except Exception as exc:
            # The existing DB pointer and gallery file remain unchanged if the new write fails.
            final_path.unlink(missing_ok=True)
            logger.exception("DeepPrint gallery storage failed for participant hash %s", _hash_user(user_id))
            raise HTTPException(status_code=500, detail={"code": "ENROLLMENT_STORAGE_FAILED", "message": "The new private gallery could not be saved; any existing gallery was preserved."}) from exc
    # The new feature-only file and database pointer are committed. Remove the
    # previous file only now; a failed replacement above leaves it untouched.
    if existing is not None:
        old_path = (_private_root() / existing["private_path"]).resolve()
        if old_path != final_path and old_path.is_relative_to(_private_root()):
            try:
                old_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove superseded DeepPrint gallery for participant hash %s",
                                 _hash_user(user_id))
    return {"status": "ENROLLED", "demo_mode": True, "user_id": user_id,
            "reference_count": 4, "mean_template_status": "READY",
            "model_id": manifest["model_id"], "model_version": manifest["version"],
            "aggregation_strategy": strategy, "preprocessing_version": PREPROCESSING_VERSION,
            "replaced_existing_gallery": existing is not None}


@router.post("/verify")
async def verify_fingerprint(user_id: str = Form(...), file: UploadFile = File(...)):
    try:
        manifest, encoder, classifier = require_deployment()
    except FingerprintModelUnavailable as exc:
        raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": str(exc)}) from exc
    with connect() as db:
        participant = db.execute("SELECT user_id FROM participants WHERE user_id=?", (user_id,)).fetchone()
        if participant is None:
            raise HTTPException(status_code=404, detail={"code": "PARTICIPANT_NOT_FOUND", "message": "Select an existing participant."})
        record = db.execute("SELECT * FROM deepprint_fingerprint_galleries WHERE user_id=?", (user_id,)).fetchone()
    if record is None or record["status"] != "ready":
        raise HTTPException(status_code=409, detail={"code": "GALLERY_NOT_ENROLLED", "message": "This participant has no valid four-reference DeepPrint gallery."})
    try:
        references, template, _gallery_metadata = _load_gallery(
            str(_private_root() / record["private_path"]), user_id,
            manifest["model_id"], manifest["checkpoint_sha256"])
        raw = _read_image(file)
        probe = encoder.encode_bytes(raw)
        pair = build_pair_features(template, probe)
        if pair.shape != (1025,):
            raise ValueError("Pair representation must contain 1025 finite values.")
        score = float(classifier.decision_function(pair.reshape(1, -1))[0])
        if not math_is_finite(score):
            raise ValueError("SVM returned a non-finite comparison score.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail={"code": "RECAPTURE_REQUIRED", "message": str(exc)}) from exc
    threshold = float(manifest["threshold"])
    accepted = score >= threshold
    now = datetime.now(timezone.utc).isoformat()
    with connect() as db:
        db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?)",
                   (str(uuid4()), user_id, "fingerprint_deepprint", manifest["model_id"], int(accepted), score,
                    threshold, now, "demo_mode_model_score"))
    return {"decision": "ACCEPTED" if accepted else "REJECTED", "accepted": accepted,
            "score": score, "threshold": threshold, "model_id": manifest["model_id"],
            "model_version": manifest["version"], "embedding_dimension": 512,
            "pair_dimension": 1025, "reference_count": int(references.shape[0]),
            "aggregation_strategy": manifest["aggregation_strategy"],
            "preprocessing_version": PREPROCESSING_VERSION,
            "reason": "gallery_mean_score_at_or_above_threshold" if accepted else "gallery_mean_score_below_threshold",
            "demo_mode": True}


def math_is_finite(value: float) -> bool:
    return bool(np.isfinite(value))

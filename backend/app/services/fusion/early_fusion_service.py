"""Isolated research Early Fusion model runtime (Face + ECAPA-TDNN only).

This module does not use the legacy handcrafted voice features, production
galleries, or the application's SQLite database. Research enrollment files hold
only extracted descriptors and an opaque random session identifier.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from ... import config

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "ml_artifacts" / "VeriSense_EarlyFusion_CREMAD"
ECAPA_PYTHON = ROOT.parent / ".venv-ecapa" / "Scripts" / "python.exe"
ECAPA_WORKER = ROOT / "scripts" / "extract_cremad_ecapa_batch.py"
GALLERY_DIR = config.DATA_DIR / "experiments" / "early_fusion_cremad" / "research_galleries"
FACE_DIM = 8_110
VOICE_DIM = 192
FACE_PAIR_DIM = 2 * FACE_DIM + 1
VOICE_PAIR_DIM = 2 * VOICE_DIM + 1
FUSED_DIM = FACE_PAIR_DIM + VOICE_PAIR_DIM
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
SESSION_RE = re.compile(r"^[0-9a-f]{32}$")


class EarlyFusionUnavailable(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _vector(values: Any, dim: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32).reshape(-1)
    if result.shape != (dim,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite {dim}-value vector")
    return result


def _unit(values: Any, dim: int, name: str) -> np.ndarray:
    result = _vector(values, dim, name)
    norm = float(np.linalg.norm(result))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"{name} has zero or invalid norm")
    return result / norm


def face_pair_features(enrollment: Any, probe: Any) -> np.ndarray:
    left, right = _vector(enrollment, FACE_DIM, "Face enrollment"), _vector(probe, FACE_DIM, "Face probe")
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    cosine = float(np.dot(left, right) / denom) if denom > 1e-12 else 0.0
    result = np.concatenate((np.abs(left - right), left * right, np.asarray([cosine], np.float32)))
    return _vector(result, FACE_PAIR_DIM, "Face pair features").reshape(1, -1)


def voice_template(references: Any) -> np.ndarray:
    matrix = np.asarray(references, dtype=np.float32)
    if matrix.shape != (4, VOICE_DIM) or not np.isfinite(matrix).all():
        raise ValueError("Voice enrollment must contain exactly four finite 192-D ECAPA embeddings")
    normalized = np.stack([_unit(row, VOICE_DIM, "ECAPA reference") for row in matrix])
    return _unit(normalized.mean(axis=0), VOICE_DIM, "ECAPA mean template")


def voice_pair_features(enrollment: Any, probe: Any) -> np.ndarray:
    left = _unit(enrollment, VOICE_DIM, "ECAPA enrollment template")
    right = _unit(probe, VOICE_DIM, "ECAPA probe")
    cosine = float(np.dot(left, right))
    result = np.concatenate((np.abs(left - right), left * right, np.asarray([cosine], np.float32)))
    return _vector(result, VOICE_PAIR_DIM, "ECAPA pair features").reshape(1, -1)


def fuse_pair_features(face_enrollment: Any, face_probe: Any,
                       voice_enrollment: Any, voice_probe: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    face = face_pair_features(face_enrollment, face_probe)
    voice = voice_pair_features(voice_enrollment, voice_probe)
    fused = np.concatenate((face, voice), axis=1)
    if fused.shape != (1, FUSED_DIM) or not np.isfinite(fused).all():
        raise ValueError(f"Fused pair vector must contain {FUSED_DIM} finite values")
    return face, voice, fused


def _package_integrity() -> tuple[dict, dict]:
    manifest_path = MODEL_DIR / "checksums.json"
    config_path = MODEL_DIR / "model_config.json"
    if not manifest_path.is_file() or not config_path.is_file():
        raise EarlyFusionUnavailable("Early Fusion research model artifacts are not installed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise EarlyFusionUnavailable("Early Fusion checksum manifest is invalid")
    for relative, expected in files.items():
        path = (MODEL_DIR / relative).resolve()
        if not path.is_relative_to(MODEL_DIR.resolve()) or not path.is_file():
            raise EarlyFusionUnavailable(f"Early Fusion artifact is missing or unsafe: {relative}")
        if _sha256_file(path) != expected:
            raise EarlyFusionUnavailable(f"Early Fusion artifact checksum mismatch: {relative}")
    if (cfg.get("face_dimension") != FACE_DIM or cfg.get("voice_dimension") != VOICE_DIM
            or cfg.get("face_pair_dimension") != FACE_PAIR_DIM
            or cfg.get("voice_pair_dimension") != VOICE_PAIR_DIM
            or cfg.get("fused_dimension") != FUSED_DIM or cfg.get("production_ready") is not False):
        raise EarlyFusionUnavailable("Early Fusion model dimensions or research status are incompatible")
    return manifest, cfg


@lru_cache(maxsize=1)
def _load_model() -> dict:
    _, cfg = _package_integrity()
    face_scaler = joblib.load(MODEL_DIR / "face_pair_scaler.joblib")
    voice_scaler = joblib.load(MODEL_DIR / "voice_pair_scaler.joblib")
    classifier = joblib.load(MODEL_DIR / "early_fusion_svm.joblib")
    if (getattr(face_scaler, "n_features_in_", None) != FACE_PAIR_DIM
            or getattr(voice_scaler, "n_features_in_", None) != VOICE_PAIR_DIM
            or getattr(classifier, "n_features_in_", None) != FUSED_DIM
            or set(np.asarray(getattr(classifier, "classes_", [])).tolist()) != {0, 1}):
        raise EarlyFusionUnavailable("Early Fusion scalers or classifier do not match the feature contract")
    threshold = float(cfg["threshold"])
    if not np.isfinite(threshold):
        raise EarlyFusionUnavailable("Early Fusion validation threshold is invalid")
    return {"face_scaler": face_scaler, "voice_scaler": voice_scaler,
            "classifier": classifier, "threshold": threshold, "config": cfg}


def status() -> dict:
    model_ready, model_error = False, None
    try:
        _load_model()
        model_ready = True
    except Exception as exc:
        model_error = f"{type(exc).__name__}: {exc}"
    try:
        from ...features import face_features
        face_ready = callable(face_features)
        face_error = None
    except Exception as exc:
        face_ready, face_error = False, f"{type(exc).__name__}: {exc}"
    try:
        from ..voice.ecapa_runtime import verify_ecapa_package
        verify_ecapa_package()
        voice_ready = ECAPA_PYTHON.is_file() and ECAPA_WORKER.is_file()
        voice_error = None if voice_ready else "Dedicated ECAPA interpreter or extraction worker is unavailable"
    except Exception as exc:
        voice_ready, voice_error = False, f"{type(exc).__name__}: {exc}"
    cfg = None
    if (MODEL_DIR / "model_config.json").is_file():
        try:
            cfg = json.loads((MODEL_DIR / "model_config.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"status": "READY" if model_ready and face_ready and voice_ready else "MODEL_UNAVAILABLE",
            "model_ready": model_ready, "model_error": model_error,
            "face_extractor_ready": face_ready, "face_error": face_error,
            "ecapa_ready": voice_ready, "ecapa_error": voice_error,
            "feature_dimensions": {"face": FACE_DIM, "voice": VOICE_DIM,
                                   "face_pair": FACE_PAIR_DIM, "voice_pair": VOICE_PAIR_DIM,
                                   "fused_pair": FUSED_DIM},
            "threshold": cfg.get("threshold") if cfg else None,
            "model_version": cfg.get("model_version") if cfg else None,
            "research_mode": True, "production_ready": False}


def _extract_voice_batch(audio: list[bytes]) -> tuple[np.ndarray, list[dict]]:
    if not ECAPA_PYTHON.is_file() or not ECAPA_WORKER.is_file():
        raise EarlyFusionUnavailable("Dedicated ECAPA runtime is unavailable")
    if len(audio) not in (1, 4) or any(not item or len(item) > MAX_UPLOAD_BYTES for item in audio):
        raise ValueError("Provide one verification WAV or exactly four enrollment WAVs (each at most 12 MiB)")
    runtime_cache = config.DATA_DIR / "experiments" / "early_fusion_cremad" / "runtime_cache"
    runtime_cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="early-fusion-") as tmp_name:
        temp = Path(tmp_name)
        rows = []
        for i, raw in enumerate(audio):
            path = temp / f"voice_{i + 1}.wav"
            path.write_bytes(raw)
            rows.append({"stem": f"voice_{i + 1}", "path": str(path), "sha256": sha256_bytes(raw)})
        manifest = temp / "input.json"
        output, metadata = temp / "features.npz", temp / "metadata.json"
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        try:
            result = subprocess.run([str(ECAPA_PYTHON), str(ECAPA_WORKER), "--manifest", str(manifest),
                                     "--output", str(output), "--metadata", str(metadata),
                                     "--runtime-cache", str(runtime_cache)],
                                    cwd=ROOT.parent, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise EarlyFusionUnavailable("ECAPA feature extraction timed out") from exc
        if result.returncode != 0 or not output.is_file() or not metadata.is_file():
            raise EarlyFusionUnavailable(f"ECAPA feature extraction failed: {result.stderr[-1200:]}")
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        with np.load(output, allow_pickle=False) as data:
            stems = data["stems"].astype(str).tolist()
            vectors = data["embeddings"].astype(np.float32)
        if len(meta.get("failures", [])) or stems != [f"voice_{i + 1}" for i in range(len(audio))]:
            reasons = "; ".join(row.get("reason", "ECAPA extraction failed") for row in meta.get("failures", []))
            raise ValueError(f"ECAPA rejected voice input: {reasons or 'incomplete embedding output'}")
        if vectors.shape != (len(audio), VOICE_DIM) or not np.isfinite(vectors).all():
            raise EarlyFusionUnavailable("ECAPA worker returned invalid embedding dimensions or values")
        return vectors, meta["successes"]


def _frame_face_descriptor(frame: np.ndarray) -> tuple[np.ndarray, dict]:
    import cv2
    from ...features import face_features
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise ValueError("Could not encode sampled face frame")
    descriptor, quality = face_features(encoded.tobytes())
    return _vector(descriptor, FACE_DIM, "Face descriptor"), quality


def _extract_face(raw: bytes, filename: str | None = None) -> tuple[np.ndarray, dict]:
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Face image is empty or exceeds the 12 MiB upload limit")
    import cv2
    from ...features import face_features
    try:
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            descriptor, quality = face_features(raw)
            return _vector(descriptor, FACE_DIM, "Face descriptor"), quality
        suffix = Path(filename or "").suffix.lower()
        if suffix not in {".flv", ".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg"}:
            raise ValueError("Provide a decodable image or supported video file")
        with tempfile.NamedTemporaryFile(prefix="early-fusion-video-", suffix=suffix, delete=False) as stream:
            path = Path(stream.name)
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        try:
            capture = cv2.VideoCapture(str(path))
            try:
                if not capture.isOpened():
                    raise ValueError("Video could not be opened")
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if frame_count <= 0:
                    raise ValueError("Video contains no decodable frames")
                indices = sorted(set(np.linspace(0, frame_count - 1, num=min(5, frame_count), dtype=int).tolist()))
                descriptors, qualities = [], []
                for frame_index in indices:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        continue
                    try:
                        descriptor, quality = _frame_face_descriptor(frame)
                        descriptors.append(descriptor); qualities.append(quality)
                    except ValueError:
                        continue
                if not descriptors:
                    raise ValueError("No sampled video frame produced a valid face descriptor")
                mean = np.mean(np.stack(descriptors), axis=0, dtype=np.float64).astype(np.float32)
                quality = {"video": True, "sampled_frame_count": len(indices),
                           "valid_face_frame_count": len(descriptors),
                           "frame_qualities": qualities,
                           "aggregation": "arithmetic_mean_of_valid_sampled_improved_v2_frame_descriptors",
                           "feature_profile": "improved_v2", "feature_dimension": FACE_DIM}
                return _vector(mean, FACE_DIM, "Aggregated face video descriptor"), quality
            finally:
                capture.release()
        finally:
            path.unlink(missing_ok=True)
    except Exception as exc:
        raise ValueError(f"Face image rejected by improved_v2 preprocessing: {exc}") from exc


def enroll(face_images: list[bytes], voice_audio: list[bytes], face_filenames: list[str] | None = None) -> dict:
    if len(face_images) != 4 or len(voice_audio) != 4:
        raise ValueError("Enrollment requires exactly four ordered face and four matching voice references")
    face_hashes = [sha256_bytes(item) for item in face_images]
    voice_hashes = [sha256_bytes(item) for item in voice_audio]
    if len(set(face_hashes)) != 4 or len(set(voice_hashes)) != 4:
        raise ValueError("Enrollment references must contain four distinct face images and four distinct WAV files")
    faces, face_quality = [], []
    face_filenames = face_filenames or [None] * 4
    if len(face_filenames) != 4:
        raise ValueError("Exactly four face filenames are required")
    for raw, filename in zip(face_images, face_filenames):
        vector, quality = _extract_face(raw, filename)
        faces.append(vector); face_quality.append(quality)
    voices, voice_quality = _extract_voice_batch(voice_audio)
    face_matrix = np.stack(faces).astype(np.float32)
    face_template = np.mean(face_matrix, axis=0, dtype=np.float64).astype(np.float32)
    voice_matrix = np.asarray(voices, dtype=np.float32)
    template_voice = voice_template(voice_matrix)
    _package_integrity()
    model = _load_model()
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    session_id = uuid4().hex
    target = GALLERY_DIR / f"{session_id}.npz"
    if target.exists():
        raise RuntimeError("Random enrollment session collision")
    temp = target.with_name(target.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, session_id=np.asarray(session_id), face_references=face_matrix,
                            face_template=face_template, voice_references=voice_matrix,
                            voice_template=template_voice,
                            face_hashes=np.asarray(face_hashes, dtype=str), voice_hashes=np.asarray(voice_hashes, dtype=str),
                            created_utc=np.asarray(datetime.now(timezone.utc).isoformat()),
                            reference_count=np.asarray(4), model_version=np.asarray(model["config"]["model_version"]))
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, target)
    return {"status": "ENROLLED", "enrollment_session_id": session_id, "reference_count": 4,
            "face_template_dimension": FACE_DIM, "voice_template_dimension": VOICE_DIM,
            "mean_template_ready": True, "face_quality": face_quality,
            "voice_quality": [row.get("quality", {}) for row in voice_quality],
            "research_mode": True, "production_ready": False}


def _load_gallery(session_id: str) -> dict:
    if not SESSION_RE.fullmatch(session_id):
        raise ValueError("Invalid Early Fusion research enrollment session")
    root = GALLERY_DIR.resolve()
    path = (root / f"{session_id}.npz").resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Early Fusion enrollment session was not found")
    try:
        with np.load(path, allow_pickle=False) as data:
            result = {key: data[key].copy() for key in data.files}
    except Exception as exc:
        raise EarlyFusionUnavailable("Early Fusion research gallery is corrupted") from exc
    if (str(result.get("session_id", "")) != session_id or int(result.get("reference_count", -1)) != 4
            or result.get("face_references", np.empty(0)).shape != (4, FACE_DIM)
            or result.get("face_template", np.empty(0)).shape != (FACE_DIM,)
            or result.get("voice_references", np.empty(0)).shape != (4, VOICE_DIM)
            or result.get("voice_template", np.empty(0)).shape != (VOICE_DIM,)
            or any(not np.isfinite(result[key]).all() for key in ("face_references", "face_template", "voice_references", "voice_template"))):
        raise EarlyFusionUnavailable("Early Fusion research gallery dimensions or values are invalid")
    if not np.allclose(result["face_template"], result["face_references"].mean(axis=0), rtol=1e-5, atol=1e-6):
        raise EarlyFusionUnavailable("Stored face template does not match its four references")
    expected_voice = voice_template(result["voice_references"])
    if not np.allclose(result["voice_template"], expected_voice, rtol=1e-5, atol=1e-6):
        raise EarlyFusionUnavailable("Stored ECAPA template does not match its four references")
    return result


def verify(session_id: str, face_probe: bytes, voice_probe: bytes, face_filename: str | None = None) -> dict:
    _package_integrity()
    gallery = _load_gallery(session_id)
    face, face_quality = _extract_face(face_probe, face_filename)
    voice_rows, voice_quality = _extract_voice_batch([voice_probe])
    face_pair, voice_pair, _ = fuse_pair_features(gallery["face_template"], face,
                                                   gallery["voice_template"], voice_rows[0])
    model = _load_model()
    normalized_face = model["face_scaler"].transform(face_pair)
    normalized_voice = model["voice_scaler"].transform(voice_pair)
    fused = np.concatenate((normalized_face, normalized_voice), axis=1)
    if fused.shape != (1, FUSED_DIM) or not np.isfinite(fused).all():
        raise EarlyFusionUnavailable("Inference fused vector failed dimension/finite checks")
    score = float(model["classifier"].decision_function(fused)[0])
    threshold = model["threshold"]
    decision = "ACCEPT" if score >= threshold else "REJECT"
    return {"status": "VERIFIED", "decision": decision, "score": score, "threshold": threshold,
            "model": model["config"]["model_version"], "modalities_used": ["Face improved_v2", "ECAPA-TDNN"],
            "face_status": "FEATURE_EXTRACTED", "voice_status": "FEATURE_EXTRACTED",
            "face_quality": face_quality, "voice_quality": voice_quality[0].get("quality", {}),
            "research_mode": True, "production_ready": False}

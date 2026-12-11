"""Private, versioned voice galleries for legacy and ECAPA speaker models."""
from __future__ import annotations

import hashlib
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ... import config


def private_gallery_root() -> Path:
    return Path(config.DATA_DIR) / "private_voice_galleries"


def _user_directory(user_id: str) -> Path:
    return private_gallery_root() / hashlib.sha256(user_id.encode("utf-8")).hexdigest()


def _normalize(row: np.ndarray) -> np.ndarray:
    vector = np.asarray(row, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if vector.shape != (192,) or not np.isfinite(vector).all() or norm <= 1e-12:
        raise ValueError("Gallery contains an invalid 192-D ECAPA embedding.")
    return vector / norm


def template_from_references(reference_embeddings: np.ndarray) -> np.ndarray:
    refs = np.asarray(reference_embeddings, dtype=np.float32)
    if refs.shape != (4, 192) or not np.isfinite(refs).all():
        raise ValueError("Exactly four finite 192-D ECAPA references are required.")
    normalized = np.stack([_normalize(row) for row in refs])
    return _normalize(normalized.mean(axis=0))


def save_ecapa_gallery(user_id: str, reference_embeddings: np.ndarray, mean_embedding: np.ndarray,
                       sample_hashes: list[str], quality_categories: list[str], *,
                       model_id: str, model_version: str, feature_config_id: str) -> Path:
    refs = np.asarray(reference_embeddings, dtype=np.float32)
    expected_mean = template_from_references(refs)
    mean = _normalize(mean_embedding)
    if not np.allclose(mean, expected_mean, rtol=1e-5, atol=1e-6):
        raise ValueError("Refusing to store a mean template that does not match the four references.")
    if (len(sample_hashes) != 4 or len(set(sample_hashes)) != 4
            or len(quality_categories) != 4):
        raise ValueError("Four distinct source hashes and quality records are required.")
    directory = _user_directory(user_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ecapa_{secrets.token_hex(16)}.npz"
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                reference_embeddings=refs,
                mean_embedding=mean,
                sha256=np.asarray(sample_hashes, dtype="U64"),
                quality_categories=np.asarray(quality_categories, dtype="U24"),
                participant_id=np.asarray(user_id),
                n_references=np.asarray(4, dtype=np.int32),
                embedding_dimension=np.asarray(192, dtype=np.int32),
                model_id=np.asarray(model_id),
                model_version=np.asarray(model_version),
                feature_config_id=np.asarray(feature_config_id),
                created_utc=np.asarray(datetime.now(timezone.utc).isoformat()),
                gallery_schema=np.asarray("ecapa_four_reference_v1"),
            )
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _safe_archive(path: str | Path):
    root = private_gallery_root().resolve()
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("Private voice gallery is missing or outside protected storage.")
    return resolved


def inspect_voice_gallery(path: str | Path, user_id: str, *, expected_model_version: str) -> dict[str, Any]:
    try:
        resolved = _safe_archive(path)
        with np.load(resolved, allow_pickle=False) as archive:
            keys = set(archive.files)
            if "features" in keys and "reference_embeddings" not in keys:
                matrix = np.asarray(archive["features"], dtype=np.float32)
                count = int(matrix.shape[0]) if matrix.ndim == 2 else 0
                return {"exists": True, "enrolled": False, "reference_count": count,
                        "mean_template_ready": False, "status": "legacy",
                        "model_version_match": False, "embedding_dimension": int(matrix.shape[1]) if matrix.ndim == 2 else None}
            owner = str(archive["participant_id"].item())
            version = str(archive["model_version"].item())
            count = int(archive["n_references"].item())
            dimension = int(archive["embedding_dimension"].item())
            refs = np.asarray(archive["reference_embeddings"], dtype=np.float32)
            mean = np.asarray(archive["mean_embedding"], dtype=np.float32)
            hashes = [str(x) for x in archive["sha256"].tolist()]
        valid = (owner == user_id and version == expected_model_version and count == 4 and dimension == 192
                 and refs.shape == (4, 192) and mean.shape == (192,) and len(hashes) == 4
                 and len(set(hashes)) == 4 and np.isfinite(refs).all() and np.isfinite(mean).all())
        if valid:
            recomputed = template_from_references(refs)
            valid = bool(np.allclose(_normalize(mean), recomputed, rtol=1e-5, atol=1e-6))
        return {"exists": True, "enrolled": bool(valid), "reference_count": count,
                "mean_template_ready": bool(valid), "status": "ready" if valid else "incompatible_or_corrupt",
                "model_version_match": version == expected_model_version,
                "embedding_dimension": dimension}
    except Exception:
        return {"exists": True, "enrolled": False, "reference_count": 0,
                "mean_template_ready": False, "status": "corrupt_or_unreadable",
                "model_version_match": False, "embedding_dimension": None}


def load_ecapa_gallery(path: str | Path, user_id: str, expected_model_version: str) -> dict[str, Any]:
    resolved = _safe_archive(path)
    status = inspect_voice_gallery(resolved, user_id, expected_model_version=expected_model_version)
    if status.get("status") == "legacy":
        raise ValueError("Legacy three-reference MFCC gallery cannot be used with ECAPA; explicit re-enrollment is required.")
    if not status.get("enrolled"):
        raise ValueError("ECAPA voice gallery is corrupt, incompatible, or owned by another account.")
    with np.load(resolved, allow_pickle=False) as archive:
        return {
            "reference_embeddings": np.asarray(archive["reference_embeddings"], dtype=np.float32),
            "mean_embedding": np.asarray(archive["mean_embedding"], dtype=np.float32),
            "sample_hashes": [str(x) for x in archive["sha256"].tolist()],
            "quality_categories": [str(x) for x in archive["quality_categories"].tolist()],
            "participant_id": str(archive["participant_id"].item()),
            "model_id": str(archive["model_id"].item()),
            "model_version": str(archive["model_version"].item()),
            "feature_config_id": str(archive["feature_config_id"].item()),
            "created_utc": str(archive["created_utc"].item()),
        }

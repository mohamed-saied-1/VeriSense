"""Integrity checks and lazy loader for the local frozen DeepPrint + SVM demo."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parents[4] / "ml_artifacts" / "VeriSense_Fingerprint"
MAX_CHECKPOINT_BYTES = 1_000_000_000
EXPECTED_EMBEDDING_DIM = 512
EXPECTED_PAIR_DIM = 2 * EXPECTED_EMBEDDING_DIM + 1


def _sha256_file(path: Path) -> str:
    stat = path.stat()
    return _sha256_cached(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=16)
def _sha256_cached(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FingerprintModelUnavailable(RuntimeError):
    pass


def _inspect_package(root_text: str) -> dict[str, Any]:
    root = Path(root_text).resolve()
    manifest_path = root / "manifests" / "model_manifest.json"
    if not manifest_path.is_file():
        return {"available": False, "status": "MODEL_UNAVAILABLE",
                "reason": "DeepPrint model manifest is missing.", "package_path": str(root)}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint = (root / manifest["checkpoint_path"]).resolve()
        svm_path = (root / manifest["svm_path"]).resolve()
        if not checkpoint.is_relative_to(root) or not checkpoint.is_file():
            raise ValueError("Checkpoint path is missing or escapes the model package.")
        if not svm_path.is_relative_to(root) or not svm_path.is_file():
            raise ValueError("SVM artifact path is missing or escapes the model package.")
        size = checkpoint.stat().st_size
        if size <= 0 or size >= MAX_CHECKPOINT_BYTES:
            raise ValueError("Checkpoint must be non-empty and smaller than 1 GB.")
        checkpoint_hash = _sha256_file(checkpoint)
        if checkpoint_hash != manifest.get("checkpoint_sha256"):
            raise ValueError("Checkpoint SHA-256 does not match the package manifest.")
        svm_hash = _sha256_file(svm_path)
        if svm_hash != manifest.get("svm_sha256"):
            raise ValueError("SVM artifact SHA-256 does not match the package manifest.")
        if manifest.get("svm_validation_status") not in {"validated", "exploratory"}:
            raise ValueError("Validation-trained SVM artifact is not marked usable for this mode.")
        dim, pair_dim, threshold = (manifest.get("embedding_dimension"),
                                    manifest.get("pair_dimension"), manifest.get("threshold"))
        if dim != EXPECTED_EMBEDDING_DIM or pair_dim != 2 * dim + 1:
            raise ValueError("DeepPrint embedding or pair dimensions do not match the verified 512/1025 contract.")
        if not isinstance(threshold, (float, int)) or not math.isfinite(float(threshold)):
            raise ValueError("A finite validation-selected SVM threshold is required.")
        if manifest.get("verification_protocol") != "four_reference_template_v1":
            raise ValueError("Unsupported DeepPrint verification protocol.")
        if manifest.get("encoder_frozen") is not True or manifest.get("encoder_weight_updates") is not False:
            raise ValueError("The DeepPrint encoder must be explicitly frozen with no weight updates.")
        if manifest.get("official_runtime_adapter_verified") is not True:
            raise ValueError("Official checkpoint inference adapter has not been validated.")
        missing_dependencies = [name for name in ("torch",) if importlib.util.find_spec(name) is None]
        if missing_dependencies:
            raise ValueError("DeepPrint runtime dependencies are missing: " + ", ".join(missing_dependencies))
        terms = manifest.get("checkpoint_license_verified") is True
        if not terms and manifest.get("demo_mode_only") is not True:
            raise ValueError("Checkpoint usage terms are unresolved and this package is not restricted to Demo Mode.")
        return {"available": True, "status": "DEMO_MODE_READY", "reason": None,
                "package_path": str(root), "model_id": manifest.get("model_id"),
                "version": manifest.get("version"), "model_variant": manifest.get("model_variant"),
                "checkpoint_size_bytes": size, "checkpoint_sha256": checkpoint_hash,
                "svm_sha256": svm_hash, "embedding_dimension": dim, "pair_dimension": pair_dim,
                "threshold": float(threshold), "aggregation_strategy": manifest.get("aggregation_strategy"),
                "preprocessing_version": manifest.get("preprocessing_version"),
                "validation": manifest.get("validation_metrics"), "test": manifest.get("test_metrics"),
                "checkpoint_license_verified": terms,
                "checkpoint_license_warning": None if terms else manifest.get("checkpoint_usage_terms"),
                "calibration_readiness": manifest.get("calibration_readiness"),
                "production_ready": manifest.get("production_ready") is True,
                "demo_mode": manifest.get("demo_mode_only") is True}
    except Exception as exc:
        return {"available": False, "status": "MODEL_UNAVAILABLE", "reason": str(exc),
                "package_path": str(root)}


def deployment_status(package_dir: Path | None = None) -> dict[str, Any]:
    """Check hashes and declared contracts without loading the 835 MiB encoder."""
    root = Path(package_dir or PACKAGE_DIR).resolve()
    return _inspect_package(str(root)).copy()


@lru_cache(maxsize=1)
def _load_verified(root_text: str, checkpoint_hash: str, svm_hash: str):
    root = Path(root_text).resolve()
    manifest = json.loads((root / "manifests" / "model_manifest.json").read_text(encoding="utf-8"))
    from .encoder import FrozenDeepPrintEncoder

    encoder = FrozenDeepPrintEncoder(root / manifest["checkpoint_path"])
    classifier = joblib.load(root / manifest["svm_path"])
    try:
        scaler = classifier.named_steps["standardscaler"]
        svc = classifier.named_steps["svc"]
        if scaler.n_features_in_ != EXPECTED_PAIR_DIM or svc.n_features_in_ != EXPECTED_PAIR_DIM:
            raise ValueError("SVM scaler/classifier dimensions do not match the 1025-value pair representation.")
        if svc.classes_.tolist() != [0, 1]:
            raise ValueError("SVM class order must use impostor=0 and genuine=1.")
    except (AttributeError, KeyError) as exc:
        raise ValueError("SVM artifact is not a StandardScaler + SVC pair pipeline.") from exc
    return manifest, encoder, classifier


def require_deployment(package_dir: Path | None = None):
    """Load and validate the encoder and classifier or fail closed."""
    root = Path(package_dir or PACKAGE_DIR).resolve()
    status = deployment_status(root)
    if not status.get("available"):
        raise FingerprintModelUnavailable(status.get("reason", "DeepPrint model unavailable."))
    try:
        return _load_verified(str(root), status["checkpoint_sha256"], status["svm_sha256"])
    except Exception as exc:
        raise FingerprintModelUnavailable(f"DeepPrint runtime load failed: {exc}") from exc

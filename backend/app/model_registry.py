"""Atomic registry and strict loader for the activated face verifier."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import DATA_DIR, MODEL_DIR

DEPLOYMENT_DIR = MODEL_DIR / "deployments"
FACE_CATALOG_PATH = DEPLOYMENT_DIR / "face_models.json"
ACTIVE_FACE_REGISTRY_PATH = MODEL_DIR / "active_face_model.json"
ORL_RUN_ID = "run_20261107T160315856420Z"
ORL_SOURCE_ARTIFACT = (
    DATA_DIR / "experiments" / "orl_gallery_mean_v1" / ORL_RUN_ID
    / "experiments" / "combined_svm" / "model.joblib"
)
ORL_SOURCE_RESULTS = (
    DATA_DIR / "experiments" / "orl_gallery_mean_v1" / ORL_RUN_ID
    / "experiments" / "combined_svm" / "result.json"
)
ORL_MODEL_ID = "orl_face_combined_svm_" + ORL_RUN_ID
ORL_MODEL_VERSION = "1.0.0-" + ORL_RUN_ID
LFW_RUN_ID = "lfw_resume_20261108T055847752536Z"
LFW_MODEL_ID = "lfw_face_combined_svm"
LFW_MODEL_VERSION = "1.0.0-" + LFW_RUN_ID
LFW_SOURCE_ARTIFACT = (
    DATA_DIR / "experiments" / "lfw_classical_adaptive" / LFW_RUN_ID
    / "models" / "combined_svm.joblib"
)
GALLERY_PROTOCOL = "gallery_mean_v1"
EXPECTED_PROFILE = "improved_v2"
EXPECTED_DESCRIPTOR_DIMENSION = 8110
EXPECTED_PAIR_DIMENSION = 16221


class FaceModelRegistryError(Exception):
    """Registry or active model configuration is missing, corrupt, or incompatible."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FaceModelRegistryError(f"Model registry file is missing: {path.name}") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise FaceModelRegistryError(f"Model registry file is unreadable: {exc}") from exc


def _pipeline_details(artifact: dict) -> tuple[Pipeline, float, dict]:
    """Validate the experiment artifact schema and normalize its threshold metadata."""
    try:
        result = artifact["result"]
        configuration = artifact["feature_configuration"]
        model = artifact["model"]
        validation = result["validation"]
        threshold = float(validation["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FaceModelRegistryError(f"Candidate artifact metadata is incomplete: {exc}") from exc
    if not isinstance(model, Pipeline):
        raise FaceModelRegistryError("Candidate estimator is not a scikit-learn Pipeline.")
    if artifact.get("feature_profile") != EXPECTED_PROFILE or result.get("feature_profile") != EXPECTED_PROFILE:
        raise FaceModelRegistryError("Candidate feature profile is not improved_v2.")
    if result.get("decision_protocol") != GALLERY_PROTOCOL or result.get("aggregation_method") != "mean":
        raise FaceModelRegistryError("Candidate is not calibrated for gallery_mean_v1 mean aggregation.")
    if result.get("algorithm") != "svm" or configuration.get("descriptor") != "combined":
        raise FaceModelRegistryError("Candidate is not the Combined HOG+LBP SVM artifact.")
    if validation.get("calibration_valid") is not True or result.get("test_scored") is not True:
        raise FaceModelRegistryError("Candidate does not contain a valid validation calibration and test result.")
    if configuration.get("sample_dimension") != EXPECTED_DESCRIPTOR_DIMENSION:
        raise FaceModelRegistryError("Candidate sample descriptor dimension is not 8,110.")
    if configuration.get("pair_dimension") != EXPECTED_PAIR_DIMENSION:
        raise FaceModelRegistryError("Candidate pair feature dimension is not 16,221.")
    if result.get("sample_feature_dimension") != EXPECTED_DESCRIPTOR_DIMENSION:
        raise FaceModelRegistryError("Candidate result sample feature dimension is not 8,110.")
    if result.get("pair_feature_dimension") != EXPECTED_PAIR_DIMENSION:
        raise FaceModelRegistryError("Candidate result pair feature dimension is not 16,221.")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise FaceModelRegistryError("Candidate validation threshold is missing or outside [0, 1].")
    try:
        scaler = model.named_steps["standardscaler"]
        classifier = model.named_steps["svc"]
    except (AttributeError, KeyError) as exc:
        raise FaceModelRegistryError("Candidate pipeline must contain StandardScaler and SVC.") from exc
    if not isinstance(scaler, StandardScaler) or scaler.n_features_in_ != EXPECTED_PAIR_DIMENSION:
        raise FaceModelRegistryError("Candidate scaler is incompatible with 16,221 pair features.")
    if not isinstance(classifier, SVC) or classifier.kernel != "rbf" or classifier.probability:
        raise FaceModelRegistryError("Candidate classifier must be the fitted RBF SVC score pipeline.")
    if not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all():
        raise FaceModelRegistryError("Candidate scaler contains non-finite parameters.")
    return model, threshold, result


def validate_face_artifact(path: Path, expected_sha256: str | None = None) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FaceModelRegistryError(f"Face-model artifact is missing: {path}")
    digest = _sha256(path)
    if expected_sha256 and digest != expected_sha256:
        raise FaceModelRegistryError("Face-model artifact SHA-256 does not match its registry record.")
    try:
        artifact = joblib.load(path)
    except Exception as exc:
        raise FaceModelRegistryError(f"Face-model artifact could not be loaded: {exc}") from exc
    model, threshold, result = _pipeline_details(artifact)
    return {
        "artifact": artifact,
        "model": model,
        "threshold": threshold,
        "result": result,
        "sha256": digest,
        "feature_profile": EXPECTED_PROFILE,
        "feature_dimension": EXPECTED_DESCRIPTOR_DIMENSION,
        "pair_feature_dimension": EXPECTED_PAIR_DIMENSION,
        "decision_protocol": GALLERY_PROTOCOL,
        "aggregation_method": "mean",
    }


def _read_catalog(path: Path | None = None) -> dict:
    catalog_path = Path(path or FACE_CATALOG_PATH)
    if not catalog_path.exists():
        return {"schema_version": 1, "models": {}}
    catalog = _read_json(catalog_path)
    if catalog.get("schema_version") != 1 or not isinstance(catalog.get("models"), dict):
        raise FaceModelRegistryError("Face-model catalog schema is invalid.")
    return catalog


def _write_catalog(catalog: dict, path: Path | None = None) -> None:
    _atomic_write_json(Path(path or FACE_CATALOG_PATH), catalog)


def _deployment_relative(path: Path) -> str:
    resolved = path.resolve()
    root = DATA_DIR.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise FaceModelRegistryError("Registered artifact path must remain inside the VeriSense data directory.") from exc


def register_orl_candidate(
    source_path: Path | None = None,
    *,
    model_dir: Path | None = None,
    data_dir: Path | None = None,
    catalog_path: Path | None = None,
) -> dict:
    """Copy the immutable experiment artifact to a versioned deployment path and register it."""
    source = Path(source_path or ORL_SOURCE_ARTIFACT)
    base_models = Path(model_dir or MODEL_DIR)
    data_root = Path(data_dir or DATA_DIR)
    if not source.is_file():
        raise FaceModelRegistryError(f"ORL experiment artifact is missing: {source}")
    source_validation = validate_face_artifact(source)
    model_id = ORL_MODEL_ID
    deploy_dir = base_models / "deployments"
    deploy_path = deploy_dir / f"{model_id}.joblib"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    source_hash = source_validation["sha256"]
    if deploy_path.exists():
        if _sha256(deploy_path) != source_hash:
            raise FaceModelRegistryError("Versioned deployment target already exists with a different hash.")
    else:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{model_id}.", suffix=".tmp", dir=deploy_dir)
        os.close(fd)
        temp_path = Path(tmp_name)
        try:
            shutil.copyfile(source, temp_path)
            with temp_path.open("r+b") as stream:
                os.fsync(stream.fileno())
            if _sha256(temp_path) != source_hash:
                raise FaceModelRegistryError("Deployment copy SHA-256 differs from the experiment source.")
            os.replace(temp_path, deploy_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    artifact = source_validation["artifact"]
    result = source_validation["result"]
    metadata = {
        "model_id": model_id,
        "model_version": ORL_MODEL_VERSION,
        "modality": "face",
        "algorithm": "svm",
        "status": "Candidate",
        "artifact_path": _deployment_relative(deploy_path) if data_root.resolve() == DATA_DIR.resolve()
        else deploy_path.resolve().relative_to(data_root.resolve()).as_posix(),
        "source_artifact_path": source.relative_to(data_root).as_posix()
        if source.resolve().is_relative_to(data_root.resolve()) else str(source),
        "sha256": source_hash,
        "feature_profile": EXPECTED_PROFILE,
        "descriptor": "HOG + uniform LBP",
        "hog_dimension": 8100,
        "lbp_dimension": 10,
        "feature_dimension": EXPECTED_DESCRIPTOR_DIMENSION,
        "pair_feature_dimension": EXPECTED_PAIR_DIMENSION,
        "decision_protocol": GALLERY_PROTOCOL,
        "aggregation_method": "mean",
        "threshold": source_validation["threshold"],
        "validation_metrics": {
            key: result["validation"].get(key)
            for key in ("auc", "far_at_threshold", "frr_at_threshold", "hter_at_threshold",
                        "threshold_candidate_count")
        },
        "test_metrics": {
            key: result["test_metrics"].get(key)
            for key in ("accuracy", "auc", "far", "frr", "eer", "eer_threshold", "confusion_matrix",
                        "genuine_trials", "impostor_trials")
        },
        "training_dataset": "AT&T ORL Face Database (datasets/face/ORL)",
        "experiment_run_id": ORL_RUN_ID,
        "experiment_id": result.get("experiment_id"),
        "training_participant_ids": result["participants"]["train"],
        "validation_participant_ids": result["participants"]["validation"],
        "test_participant_ids": result["participants"]["test"],
        "algorithm_parameters": result["algorithm_parameters"],
        "created_utc": artifact["created_utc"],
    }
    catalog_file = Path(catalog_path or FACE_CATALOG_PATH)
    catalog = _read_catalog(catalog_file)
    catalog["models"][model_id] = metadata
    catalog["models"]["backup_legacy_face_svm"] = _legacy_backup_entry(
        base_models / "face_svm.joblib", "backup_legacy_face_svm", "svm", data_root
    )
    catalog["models"]["backup_legacy_face_random_forest"] = _legacy_backup_entry(
        base_models / "face_random_forest.joblib", "backup_legacy_face_random_forest", "random_forest", data_root
    )
    _write_catalog(catalog, catalog_file)
    # Re-load the copied artifact and verify both schema and hash before reporting registration.
    validate_face_artifact(deploy_path, source_hash)
    return metadata


def register_lfw_candidate(
    source_path: Path | None = None,
    *,
    model_dir: Path | None = None,
    data_dir: Path | None = None,
    catalog_path: Path | None = None,
) -> dict:
    """Safely deploy the original LFW Combined SVM artifact and preserve ORL as rollback."""
    source = Path(source_path or LFW_SOURCE_ARTIFACT)
    models_root = Path(model_dir or MODEL_DIR)
    data_root = Path(data_dir or DATA_DIR).resolve()
    if not source.is_file():
        raise FaceModelRegistryError(f"LFW experiment artifact is missing: {source}")
    source = source.resolve()
    source_validation = validate_face_artifact(source)
    artifact = source_validation["artifact"]
    result = source_validation["result"]
    metadata_blob = artifact.get("artifact_metadata", {})
    run_id = metadata_blob.get("run_id")
    candidate_key = metadata_blob.get("candidate_key")
    if run_id != LFW_RUN_ID or candidate_key != "combined_svm":
        raise FaceModelRegistryError("Source is not the original LFW combined_svm experiment candidate.")

    catalog_file = Path(catalog_path or FACE_CATALOG_PATH)
    catalog = _read_catalog(catalog_file)
    pointer = _active_config() if catalog_path is None else None
    if pointer and pointer.get("active_face_model_id") not in (ORL_MODEL_ID, LFW_MODEL_ID):
        raise FaceModelRegistryError("Refusing LFW deployment because an unexpected face model is currently active.")
    orl_entry = catalog["models"].get(ORL_MODEL_ID)
    if not orl_entry:
        raise FaceModelRegistryError("The currently deployed ORL model is not registered for rollback.")
    orl_path = (data_root / orl_entry.get("artifact_path", "")).resolve()
    try:
        orl_path.relative_to(data_root)
    except ValueError as exc:
        raise FaceModelRegistryError("Registered ORL backup path escapes the data directory.") from exc
    orl_validation = validate_face_artifact(orl_path, orl_entry.get("sha256"))
    if (orl_validation["decision_protocol"] != GALLERY_PROTOCOL
            or orl_validation["feature_profile"] != EXPECTED_PROFILE):
        raise FaceModelRegistryError("Registered ORL rollback artifact is not gallery-compatible.")

    model_id = LFW_MODEL_ID
    model_version = LFW_MODEL_VERSION
    deploy_path = models_root / "deployments" / f"{model_id}_{run_id}.joblib"
    deploy_path.parent.mkdir(parents=True, exist_ok=True)
    source_hash = source_validation["sha256"]
    if deploy_path.exists():
        if _sha256(deploy_path) != source_hash:
            raise FaceModelRegistryError("Versioned LFW deployment target exists with a different hash.")
    else:
        fd, temp_name = tempfile.mkstemp(prefix=f".{model_id}.", suffix=".tmp", dir=deploy_path.parent)
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            shutil.copyfile(source, temp_path)
            with temp_path.open("r+b") as stream:
                os.fsync(stream.fileno())
            if _sha256(temp_path) != source_hash:
                raise FaceModelRegistryError("LFW deployment copy SHA-256 differs from the source artifact.")
            os.replace(temp_path, deploy_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    validated_copy = validate_face_artifact(deploy_path, source_hash)
    if validated_copy["threshold"] != source_validation["threshold"]:
        raise FaceModelRegistryError("LFW deployment copy threshold differs from its source artifact.")

    validation = result["validation"]
    test = result["test_metrics"]
    parameters = metadata_blob.get("algorithm_parameters") or artifact["model"].named_steps["svc"].get_params()
    try:
        deployment_relative = deploy_path.resolve().relative_to(data_root).as_posix()
        source_relative = source.relative_to(data_root).as_posix()
    except ValueError as exc:
        raise FaceModelRegistryError("LFW source and deployment paths must be inside the configured data directory.") from exc
    metadata = {
        "model_id": model_id,
        "model_version": model_version,
        "modality": "face",
        "algorithm": "svm",
        "status": "Candidate",
        "artifact_path": deployment_relative,
        "source_artifact_path": source_relative,
        "sha256": source_hash,
        "feature_profile": EXPECTED_PROFILE,
        "descriptor": "HOG + uniform LBP",
        "hog_dimension": 8100,
        "lbp_dimension": 10,
        "feature_dimension": EXPECTED_DESCRIPTOR_DIMENSION,
        "pair_feature_dimension": EXPECTED_PAIR_DIMENSION,
        "decision_protocol": GALLERY_PROTOCOL,
        "aggregation_method": "mean",
        "threshold": source_validation["threshold"],
        "training_dataset": "Labeled Faces in the Wild (datasets/face/LFW)",
        "experiment_run_id": run_id,
        "experiment_id": candidate_key,
        "validation_metrics": {
            "auc": validation["auc"],
            "far": validation["far_at_threshold"],
            "frr": validation["frr_at_threshold"],
            "hter": validation["hter_at_threshold"],
            "accuracy": validation.get("accuracy_at_threshold"),
            "genuine_trials": result.get("genuine_trials_validation"),
            "impostor_trials": result.get("impostor_trials_validation"),
        },
        "test_metrics": {
            key: test.get(key) for key in
            ("accuracy", "auc", "far", "frr", "eer", "confusion_matrix", "genuine_trials", "impostor_trials")
        },
        "algorithm_parameters": parameters,
        "training_participant_count": len(result["participants"]["train"]),
        "validation_participant_count": len(result["participants"]["validation"]),
        "test_participant_count": len(result["participants"]["test"]),
        "created_utc": _utc_now(),
    }
    orl_entry["status"] = "Backup"
    orl_entry["backup_reason"] = "Preserved gallery_mean_v1 ORL deployment; safe rollback candidate."
    catalog["models"][model_id] = metadata
    _write_catalog(catalog, catalog_file)
    return metadata


def _legacy_backup_entry(path: Path, model_id: str, algorithm: str, data_root: Path | None = None) -> dict:
    if not path.is_file():
        raise FaceModelRegistryError(f"Required legacy backup is missing: {path.name}")
    try:
        old = joblib.load(path)
        metrics = old.get("result", {})
    except Exception as exc:
        raise FaceModelRegistryError(f"Legacy backup could not be inspected: {exc}") from exc
    data_root = Path(data_root or DATA_DIR).resolve()
    return {
        "model_id": model_id,
        "model_version": "legacy-backup",
        "modality": "face",
        "algorithm": algorithm,
        "status": "Backup",
        "artifact_path": path.resolve().relative_to(data_root).as_posix(),
        "sha256": _sha256(path),
        "feature_profile": old.get("feature_profile", "legacy_v1"),
        "descriptor": "legacy face descriptor",
        "decision_protocol": old.get("decision_protocol", "legacy_pair_threshold"),
        "threshold": old.get("threshold"),
        "experiment_run_id": metrics.get("experiment_id"),
        "compatibility_note": "Preserved for maintenance; incompatible with gallery_mean_v1 verification.",
    }


def _active_config(path: Path | None = None) -> dict | None:
    registry_path = Path(path or ACTIVE_FACE_REGISTRY_PATH)
    if not registry_path.exists():
        return None
    registry = _read_json(registry_path)
    if registry.get("schema_version") != 1:
        raise FaceModelRegistryError("Active face-model registry schema is unsupported.")
    active_id = registry.get("active_face_model_id")
    if not isinstance(active_id, str) or not active_id:
        raise FaceModelRegistryError("Active face-model registry has no active model ID.")
    return registry


def activate_face_model(
    model_id: str,
    *,
    catalog_path: Path | None = None,
    registry_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    catalog = _read_catalog(catalog_path)
    entry = catalog["models"].get(model_id)
    if not entry:
        raise FaceModelRegistryError(f"Face model is not registered as a candidate or backup: {model_id}")
    data_root = Path(data_dir or DATA_DIR).resolve()
    artifact_path = (data_root / entry["artifact_path"]).resolve()
    try:
        artifact_path.relative_to(data_root)
    except ValueError as exc:
        raise FaceModelRegistryError("Registered artifact escapes the data directory.") from exc
    if entry.get("status") == "Backup":
        if not artifact_path.is_file() or _sha256(artifact_path) != entry.get("sha256"):
            raise FaceModelRegistryError("Selected Backup artifact is missing or its hash changed.")
        if entry.get("decision_protocol") == GALLERY_PROTOCOL:
            validate_face_artifact(artifact_path, entry.get("sha256"))
        else:
            try:
                joblib.load(artifact_path)
            except Exception as exc:
                raise FaceModelRegistryError(f"Selected Backup artifact cannot be loaded: {exc}") from exc
    else:
        validated = validate_face_artifact(artifact_path, entry.get("sha256"))
        if validated["decision_protocol"] != GALLERY_PROTOCOL:
            raise FaceModelRegistryError("Selected face candidate failed gallery_mean_v1 compatibility checks.")
    old = _active_config(registry_path)
    registry = {
        "schema_version": 1,
        "active_face_model_id": model_id,
        "previous_face_model_id": old.get("active_face_model_id") if old else None,
        "updated_utc": _utc_now(),
    }
    _atomic_write_json(Path(registry_path or ACTIVE_FACE_REGISTRY_PATH), registry)
    return registry


def rollback_face_model(model_id: str | None = None, **kwargs) -> dict:
    current = _active_config(kwargs.get("registry_path"))
    catalog = _read_catalog(kwargs.get("catalog_path"))
    target = model_id or (current or {}).get("previous_face_model_id")
    if not target:
        target = next(
            (key for key, value in catalog["models"].items() if value.get("status") == "Backup"),
            None,
        )
    if not target:
        raise FaceModelRegistryError("No registered backup model is available for rollback.")
    if catalog["models"].get(target, {}).get("status") != "Backup":
        raise FaceModelRegistryError("Rollback target must be a registered Backup model.")
    return activate_face_model(target, **kwargs)


def update_active_face_threshold(
    threshold: float,
    *,
    catalog_path: Path | None = None,
    registry_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    """Atomically override only the active model threshold, retaining rollback history."""
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise FaceModelRegistryError("Threshold must be a finite number between 0 and 1.") from exc
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise FaceModelRegistryError("Threshold must be a finite number between 0 and 1.")
    pointer_path = Path(registry_path or ACTIVE_FACE_REGISTRY_PATH)
    pointer = _active_config(pointer_path)
    if pointer is None:
        raise FaceModelRegistryError("No active face model is configured.")
    catalog = _read_catalog(catalog_path)
    model_id = pointer["active_face_model_id"]
    entry = catalog["models"].get(model_id)
    if not entry:
        raise FaceModelRegistryError("Active face model is absent from the model catalog.")
    if entry.get("decision_protocol") != GALLERY_PROTOCOL:
        raise FaceModelRegistryError("Manual threshold editing requires a gallery_mean_v1 model.")
    data_root = Path(data_dir or DATA_DIR).resolve()
    artifact_path = (data_root / entry["artifact_path"]).resolve()
    try:
        artifact_path.relative_to(data_root)
    except ValueError as exc:
        raise FaceModelRegistryError("Active face-model path escapes the data directory.") from exc
    validated = validate_face_artifact(artifact_path, entry.get("sha256"))
    if entry.get("feature_profile") != validated["feature_profile"]:
        raise FaceModelRegistryError("Active registry feature profile does not match the artifact.")
    current = float(pointer.get("threshold_override", entry.get("threshold", validated["threshold"])))
    if not np.isfinite(current) or not 0.0 <= current <= 1.0:
        raise FaceModelRegistryError("Current active threshold is invalid; refusing to overwrite it.")
    history = list(pointer.get("threshold_history", []))
    history.append({"model_id": model_id, "threshold": current, "saved_utc": _utc_now()})
    updated = dict(pointer)
    updated.update({"threshold_override": value, "threshold_history": history, "updated_utc": _utc_now()})
    _atomic_write_json(pointer_path, updated)
    return {"model_id": model_id, "threshold": value, "previous_threshold": current,
            "threshold_history": history, "updated_utc": updated["updated_utc"]}


def rollback_active_face_threshold(
    *,
    registry_path: Path | None = None,
) -> dict:
    """Restore the most recently saved active threshold without touching model files."""
    pointer_path = Path(registry_path or ACTIVE_FACE_REGISTRY_PATH)
    pointer = _active_config(pointer_path)
    if pointer is None:
        raise FaceModelRegistryError("No active face model is configured.")
    history = list(pointer.get("threshold_history", []))
    if not history:
        raise FaceModelRegistryError("No previous active threshold is available for rollback.")
    previous = history.pop()
    if previous.get("model_id") != pointer.get("active_face_model_id"):
        raise FaceModelRegistryError("Saved threshold belongs to a different model; refusing rollback.")
    threshold = float(previous.get("threshold"))
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise FaceModelRegistryError("Saved rollback threshold is invalid.")
    updated = dict(pointer)
    updated.update({"threshold_override": threshold, "threshold_history": history, "updated_utc": _utc_now()})
    _atomic_write_json(pointer_path, updated)
    return {"model_id": pointer["active_face_model_id"], "threshold": threshold,
            "threshold_history": history, "updated_utc": updated["updated_utc"]}


def list_face_models(
    *, catalog_path: Path | None = None, registry_path: Path | None = None
) -> dict:
    catalog = _read_catalog(catalog_path)
    active = _active_config(registry_path)
    active_id = active.get("active_face_model_id") if active else None
    entries = []
    for model_id, metadata in catalog["models"].items():
        item = dict(metadata)
        item["calibrated_threshold"] = metadata.get("threshold")
        item["registered_status"] = metadata.get("status", "Candidate")
        item["status"] = "Active" if model_id == active_id else metadata.get("status", "Candidate")
        item["is_active"] = model_id == active_id
        if model_id == active_id:
            item["threshold"] = active.get("threshold_override", metadata.get("threshold"))
            item["previous_threshold"] = (
                active.get("threshold_history", [])[-1].get("threshold")
                if active.get("threshold_history") else None
            )
        entries.append(item)
    return {
        "active_face_model_id": active_id,
        "models": sorted(entries, key=lambda item: (
            0 if item.get("is_active") else 1,
            0 if item.get("status") == "Candidate" else 1,
            item["model_id"],
        )),
    }


def load_active_face_model() -> dict:
    registry = _active_config()
    if registry is None:
        raise FaceModelRegistryError("No active face model is configured; no legacy fallback was attempted.")
    model_id = registry["active_face_model_id"]
    catalog = _read_catalog()
    entry = catalog["models"].get(model_id)
    if not entry:
        raise FaceModelRegistryError("Active face model ID is absent from the registered model catalog.")
    artifact_path = (DATA_DIR / entry["artifact_path"]).resolve()
    try:
        artifact_path.relative_to(DATA_DIR.resolve())
    except ValueError as exc:
        raise FaceModelRegistryError("Active face-model path escapes the data directory.") from exc
    if entry.get("status") == "Backup":
        if not artifact_path.is_file() or _sha256(artifact_path) != entry.get("sha256"):
            raise FaceModelRegistryError("Active Backup artifact is missing or its SHA-256 changed.")
        if entry.get("decision_protocol") != GALLERY_PROTOCOL:
            try:
                joblib.load(artifact_path)
            except Exception as exc:
                raise FaceModelRegistryError(f"Active Backup artifact cannot be loaded: {exc}") from exc
            raise FaceModelRegistryError(
                "The active registry points to a legacy Backup incompatible with gallery_mean_v1; "
                "activate a validated gallery-calibrated candidate."
            )
    validated = validate_face_artifact(artifact_path, entry.get("sha256"))
    if validated["decision_protocol"] != GALLERY_PROTOCOL:
        raise FaceModelRegistryError(
            "The active registry points to a legacy Backup incompatible with gallery_mean_v1; "
            "activate a validated gallery-calibrated candidate."
        )
    if entry.get("feature_profile") != EXPECTED_PROFILE:
        raise FaceModelRegistryError("Active registry feature profile does not match the artifact.")
    active_threshold = float(registry.get("threshold_override", validated["threshold"]))
    if not np.isfinite(active_threshold) or not 0.0 <= active_threshold <= 1.0:
        raise FaceModelRegistryError("Active face threshold override is invalid.")
    normalized = dict(validated["artifact"])
    normalized.update({
        "model": validated["model"],
        "threshold": active_threshold,
        "calibrated_threshold": validated["threshold"],
        "model_id": model_id,
        "model_version": entry["model_version"],
        "modality": "face",
        "algorithm": "svm",
        "feature_profile": EXPECTED_PROFILE,
        "decision_protocol": GALLERY_PROTOCOL,
        "aggregation_method": "mean",
        "calibration_valid": True,
        "registry_status": "Active",
        "registry_metadata": entry,
    })
    return normalized


def resolve_registered_face_model(model_id: str) -> dict:
    """Load a named registered model for activation/integration diagnostics only."""
    catalog = _read_catalog()
    entry = catalog["models"].get(model_id)
    if not entry:
        raise FaceModelRegistryError(f"Face model is not registered: {model_id}")
    path = (DATA_DIR / entry["artifact_path"]).resolve()
    validated = validate_face_artifact(path, entry.get("sha256"))
    artifact = dict(validated["artifact"])
    artifact.update({
        "threshold": validated["threshold"],
        "model_id": model_id,
        "model_version": entry.get("model_version"),
        "modality": "face",
        "algorithm": "svm",
        "feature_profile": EXPECTED_PROFILE,
        "decision_protocol": GALLERY_PROTOCOL,
        "aggregation_method": "mean",
        "calibration_valid": True,
        "registry_metadata": entry,
    })
    return artifact

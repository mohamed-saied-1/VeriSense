"""Application adapter for the supplied, frozen ECAPA speaker package.

Command recognition remains delegated to the existing frozen Whisper runtime.
Uploaded speaker audio is written only to a short-lived temporary file because
the source package's official preprocessing API accepts paths; temporary files
are removed immediately after feature extraction.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ... import config
from .package_runtime import COMMANDS, PACKAGE_ROOT, VoicePackageError, VoiceRuntime, _load_module


ECAPA_PACKAGE_ROOT = (Path(__file__).resolve().parents[3] / "ml_artifacts"
                      / "VeriSense_ECAPA_Speaker_Verification"
                      / "VeriSense_ECAPA_Speaker_Verification")
EXPECTED_SKLEARN = "1.6.1"
ENROLLMENT_MIN_SECONDS = 3.0
ENROLLMENT_MAX_SECONDS = 8.0


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_ecapa_package(root: Path = ECAPA_PACKAGE_ROOT) -> dict[str, str]:
    root = root.resolve()
    manifest_path = root / "checksums.sha256"
    if not manifest_path.is_file():
        raise VoicePackageError("ECAPA package checksum file is missing.")
    checked: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        relative = relative.strip().lstrip("*")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise VoicePackageError(f"ECAPA package file is missing or unsafe: {relative}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != expected.lower():
            raise VoicePackageError(f"ECAPA package SHA-256 mismatch: {relative}")
        checked[relative] = digest
    if len(checked) != 12:
        raise VoicePackageError(f"Expected 12 checked ECAPA payload files, found {len(checked)}.")
    return checked


class IntegratedVoiceRuntime:
    """ECAPA speaker verifier plus the existing Whisper command recognizer."""

    def __init__(self, speaker: Any, command_runtime: VoiceRuntime, manifest: dict[str, Any],
                 policy: dict[str, Any], feature_config_id: str):
        self.speaker = speaker
        self.command_runtime = command_runtime
        self.manifest = manifest
        self.policy = policy
        self.feature_config_id = feature_config_id
        self.model_version = str(manifest["model_version"])
        self.root = PACKAGE_ROOT
        self.commands = COMMANDS

    @classmethod
    def load(cls, *, ecapa_root: Path = ECAPA_PACKAGE_ROOT, load_command_model: bool = True) -> "IntegratedVoiceRuntime":
        checked = verify_ecapa_package(ecapa_root)
        manifest = _read_json(ecapa_root / "model_manifest.json")
        speaker_dir = ecapa_root / "speaker_verification"
        feature_doc = _read_json(speaker_dir / "feature_config.json")
        policy = _read_json(speaker_dir / "threshold_policy.json")
        if (manifest.get("embedding_dimension") != 192 or manifest.get("pair_feature_dimension") != 385
                or manifest.get("enrollment_references") != 4 or policy.get("n_references") != 4
                or policy.get("embedding_dimension") != 192 or policy.get("pair_feature_dimension") != 385
                or feature_doc.get("version") != "2.0.0-ecapa"
                or policy.get("gallery_aggregation") != "L2-normalize four embeddings; arithmetic mean; L2-normalize resulting template"
                or policy.get("positive_class") != "genuine; SVM decision_function >= global_threshold -> ACCEPTED"):
            raise VoicePackageError("ECAPA package feature dimensions, profile, or four-reference policy are incompatible.")
        threshold = float(policy["global_threshold"])
        if not np.isfinite(threshold) or threshold != float(manifest["threshold"]):
            raise VoicePackageError("ECAPA threshold metadata is missing, invalid, or inconsistent.")
        if policy.get("threshold_source", "").find("validation-only") < 0:
            raise VoicePackageError("ECAPA threshold does not identify validation-only calibration provenance.")
        svm_relative = "speaker_verification/speaker_ecapa_pair_svm.joblib"
        svm_hash = checked.get(svm_relative)
        if not svm_hash or svm_hash != manifest.get("svm_sha256"):
            raise VoicePackageError("ECAPA SVM checksum does not match its model manifest.")
        encoder_files = [name for name in checked if name.startswith("speaker_verification/ecapa_encoder/")]
        checkpoint_bytes = sum((ecapa_root / name).stat().st_size for name in encoder_files)
        if checkpoint_bytes != int(manifest.get("checkpoint_bytes", -1)):
            raise VoicePackageError("ECAPA checkpoint directory is incomplete or its byte inventory differs from the manifest.")
        # Check the per-file checkpoint hashes and also ensure the SVM records the same encoder identity.
        if manifest.get("encoder_sha256") != policy.get("encoder_sha256"):
            raise VoicePackageError("ECAPA encoder identity differs between model and threshold manifests.")

        import sklearn
        if sklearn.__version__ != EXPECTED_SKLEARN:
            raise VoicePackageError(
                f"ECAPA SVM requires scikit-learn {EXPECTED_SKLEARN}; found {sklearn.__version__}. "
                "Use the isolated ECAPA environment before enabling speaker verification."
            )
        svm_bundle = joblib.load(speaker_dir / "speaker_ecapa_pair_svm.joblib")
        expected_order = ["abs_difference_192", "elementwise_product_192", "cosine_similarity_1"]
        if (not isinstance(svm_bundle, dict) or int(svm_bundle.get("embedding_dimension", -1)) != 192
                or int(svm_bundle.get("pair_feature_dimension", -1)) != 385
                or int(svm_bundle.get("n_references", -1)) != 4
                or svm_bundle.get("pair_feature_order") != expected_order
                or svm_bundle.get("encoder_sha256") != manifest.get("encoder_sha256")):
            raise VoicePackageError("ECAPA SVM artifact metadata is incompatible with the declared 385-value pair contract.")
        classifier = svm_bundle.get("classifier")
        if (getattr(classifier, "n_features_in_", None) != 385
                or set(np.asarray(getattr(classifier, "classes_", [])).tolist()) != {0, 1}):
            raise VoicePackageError("ECAPA SVM pipeline must accept exactly 385 pair features.")
        final_estimator = classifier.steps[-1][1] if hasattr(classifier, "steps") else classifier
        if (not hasattr(final_estimator, "decision_function")
                or final_estimator.get_params().get("kernel") != "linear"
                or float(final_estimator.get_params().get("C", -1)) != 0.1):
            raise VoicePackageError("Loaded ECAPA estimator does not match the packaged linear SVM configuration.")

        # SpeechBrain's exported YAML names a Hugging Face model and the .txt label
        # file, although the archive ships local checkpoint files and label_encoder.ckpt.
        # Create a private, checksum-derived YAML copy that points only at these local
        # files; package files and weights are never changed and network access is disabled.
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import FetchConfig, LocalStrategy
        cache_root = Path(config.DATA_DIR) / "private_voice_galleries" / ".ecapa_runtime" / manifest["encoder_sha256"]
        cache_root.mkdir(parents=True, exist_ok=True)
        source_dir = (ecapa_root / "speaker_verification" / "ecapa_encoder").resolve()
        yaml_text = (source_dir / "hyperparams.yaml").read_text(encoding="utf-8")
        old_pretrained_path = "pretrained_path: speechbrain/spkrec-ecapa-voxceleb"
        if yaml_text.count(old_pretrained_path) != 1 or yaml_text.count("label_encoder.txt") != 1:
            raise VoicePackageError("ECAPA checkpoint YAML does not match the inspected package layout.")
        yaml_text = yaml_text.replace(old_pretrained_path, f'pretrained_path: "{source_dir.as_posix()}"')
        yaml_text = yaml_text.replace("label_encoder.txt", "label_encoder.ckpt")
        local_yaml = cache_root / "hyperparams.local.yaml"
        local_yaml.write_text(yaml_text, encoding="utf-8")
        encoder = EncoderClassifier.from_hparams(
            source=str(source_dir), hparams_file=str(local_yaml), savedir=str(cache_root / "speechbrain_cache"),
            run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY,
            fetch_config=FetchConfig(allow_network=False),
        )
        for parameter in encoder.mods.parameters():
            parameter.requires_grad_(False)
        encoder.mods.eval()

        feature_module = _load_module(speaker_dir / "feature_extractor.py", "verisense_ecapa_feature_extractor")
        speaker_class_module = _load_module(speaker_dir / "ecapa_speaker_runtime.py", "verisense_ecapa_speaker_runtime")
        speaker = speaker_class_module.ECAPASpeakerRuntime(
            encoder, feature_module, feature_doc["config"], classifier, policy,
            Path(config.DATA_DIR) / "private_voice_galleries", manifest["model_version"], device="cpu",
        )
        # Load the old package only for its Whisper command subsystem. This path skips
        # loading or using its superseded MFCC feature extractor, SVM, and threshold.
        command_runtime = VoiceRuntime.load(load_command_model=load_command_model, load_speaker_model=False)
        feature_config_id = f"{feature_doc.get('version')}:{feature_doc.get('config_hash')}"
        return cls(speaker, command_runtime, manifest, policy, feature_config_id)

    @property
    def command_ready(self) -> bool:
        return self.command_runtime.command_ready

    @property
    def command_error(self) -> str | None:
        return self.command_runtime.command_error

    @staticmethod
    def _extract_path(raw: bytes, *, enrollment: bool = False) -> tuple[str, Path]:
        incoming = Path(config.DATA_DIR) / "private_voice_galleries" / ".incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(prefix="voice-", suffix=".wav", dir=incoming, delete=False)
        try:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            handle.close()
        return handle.name, Path(handle.name)

    def extract(self, raw: bytes, *, enrollment: bool = False) -> tuple[np.ndarray, dict[str, Any], str]:
        if not raw:
            raise ValueError("Audio recording is empty.")
        path: Path | None = None
        try:
            _, path = self._extract_path(raw, enrollment=enrollment)
            result = self.speaker.extract_voice_features(path)
            if not result.get("ok") or result.get("features") is None:
                reason = result.get("reason") or "Audio failed packaged ECAPA preprocessing."
                raise ValueError(f"RECAPTURE_REQUIRED: {reason}")
            features = np.asarray(result["features"], dtype=np.float32).reshape(-1)
            if features.shape != (192,) or not np.isfinite(features).all():
                raise ValueError("ECAPA extractor must return 192 finite values.")
            quality = dict(result.get("quality") or {})
            duration = float(quality.get("duration_sec", 0.0))
            quality["recorded_duration_sec"] = duration
            if enrollment and not ENROLLMENT_MIN_SECONDS <= duration <= ENROLLMENT_MAX_SECONDS:
                raise ValueError("Each enrollment recording must be between 3 and 8 seconds.")
            if quality.get("category") == "POOR":
                raise ValueError("RECAPTURE_REQUIRED: audio quality is poor; record again.")
            digest = str(result.get("sha256") or hashlib.sha256(raw).hexdigest())
            return features, quality, digest
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    def score(self, gallery: Any, query: np.ndarray) -> dict[str, Any]:
        if isinstance(gallery, dict):
            refs = np.asarray(gallery["reference_embeddings"], dtype=np.float32)
            mean_template = np.asarray(gallery["mean_embedding"], dtype=np.float32)
        else:
            refs = np.asarray(gallery, dtype=np.float32)
            mean_template = self.speaker._template(refs)
        if refs.shape != (4, 192) or not np.isfinite(refs).all():
            raise ValueError("Private ECAPA gallery must contain four finite 192-D references.")
        details = self.speaker.score_template(query, mean_template)
        decision, threshold = self.speaker.decide(details["mean_score"])
        reference_cosines = [float(np.dot(row, np.asarray(query, dtype=np.float32))) for row in refs]
        return {**details, "decision": decision, "threshold": threshold,
                "reference_cosine_similarities": reference_cosines,
                "score_type": self.policy["score_type"],
                "aggregation_method": "normalized_mean_template_v1"}

    def classify_command(self, raw: bytes) -> dict[str, Any]:
        return self.command_runtime.classify_command(raw)

    def load_gallery(self, path: str | Path, user_id: str) -> dict[str, Any]:
        from .voice_gallery import load_ecapa_gallery
        return load_ecapa_gallery(path, user_id, self.model_version)

    def gallery_status(self, path: str | Path, user_id: str) -> dict[str, Any]:
        from .voice_gallery import inspect_voice_gallery
        return inspect_voice_gallery(path, user_id, expected_model_version=self.model_version)

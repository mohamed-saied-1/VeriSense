"""Verified local runtimes for the exported VeriSense voice package.

Speaker identity features and phrase-command embeddings are intentionally kept
separate. This module never imports the Colab participant gallery.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import soundfile as sf

from ... import config


PACKAGE_ROOT = (Path(__file__).resolve().parents[3] / "ml_artifacts" / "VeriSense_Voice_Model_Package"
                / "VeriSense_Voice_Model_Package")
MIN_CLIP_SECONDS = 3.0
MAX_CLIP_SECONDS = 8.0
SPEAKER_THRESHOLD = None  # Populated from the verified package policy.
COMMANDS = ("OPEN_DASHBOARD", "OPEN_ANALYTICS", "SHOW_PROFILE", "OPEN_REPORTS", "OPEN_HISTORY")
COMMAND_SAMPLE_RATE = 16000
COMMAND_MIN_AUDIO_SECONDS = 0.25  # Whisper encoder's actual minimum: 4,000 samples at 16 kHz.
COMMAND_MIN_ACTIVE_SPEECH_SECONDS = 0.16  # Exported command quality policy.
COMMAND_MAX_AUDIO_SECONDS = 6.0  # Loaded from the packaged embedding config at runtime.


class VoicePackageError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_package_integrity(root: Path = PACKAGE_ROOT) -> dict[str, str]:
    sums = root / "SHA256SUMS.txt"
    if not sums.is_file():
        raise VoicePackageError("Voice model package checksum manifest is missing.")
    checked: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = (root / relative.strip()).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise VoicePackageError(f"Voice package file is missing or invalid: {relative.strip()}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if not secrets.compare_digest(expected.lower(), actual):
            raise VoicePackageError(f"Voice package hash mismatch: {relative.strip()}")
        checked[relative.strip()] = actual
    if not checked:
        raise VoicePackageError("Voice package checksum manifest is empty.")
    return checked


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise VoicePackageError(f"Could not load local voice runtime module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class VoiceRuntime:
    root: Path
    feature_module: Any
    speaker_model: Any
    feature_config: dict[str, Any]
    normalizer: dict[str, Any]
    speaker_threshold: float
    model_version: str
    commands: tuple[str, ...]
    command_module: Any | None = None
    command_runtime: Any | None = None
    command_error: str | None = None

    @classmethod
    def load(cls, root: Path = PACKAGE_ROOT, *, load_command_model: bool = True,
             load_speaker_model: bool = True) -> "VoiceRuntime":
        verify_package_integrity(root)
        # The legacy package version is retained only as metadata for the
        # Whisper command adapter when ECAPA owns speaker verification.
        model_meta = _json(root / "speaker_verification" / "speaker_metadata.json")
        if load_speaker_model:
            cfg_file = _json(root / "speaker_verification" / "feature_config.json")
            cfg = cfg_file["config"]
            if int(cfg_file.get("feature_dim", -1)) != 124 or int(cfg_file.get("pair_feature_dim", -1)) != 249:
                raise VoicePackageError("Legacy speaker feature dimensions are incompatible (expected 124/249).")
            feature_module = _load_module(root / "speaker_verification" / "feature_extractor.py", "verisense_exported_speaker_features")
            selected = model_meta.get("selected_model")
            if selected != "svm":
                raise VoicePackageError("Legacy speaker model selection is not the recorded SVM candidate.")
            model_entry = model_meta["models"][selected]
            model_path = root / "speaker_verification" / model_entry["file"]
            if hashlib.sha256(model_path.read_bytes()).hexdigest() != model_entry["sha256"]:
                raise VoicePackageError("Legacy speaker estimator hash does not match speaker metadata.")
            model = joblib.load(model_path)
            if getattr(model, "n_features_in_", None) != 249 or set(np.asarray(model.classes_).tolist()) != {0, 1}:
                raise VoicePackageError("Legacy speaker estimator must accept 249 pair values and classes {0,1}.")
            normalizer = _json(root / "speaker_verification" / "utterance_normalizer.json")
            if (not normalizer.get("enabled") or len(normalizer.get("mean", [])) != 124
                    or len(normalizer.get("std", [])) != 124):
                raise VoicePackageError("Legacy speaker utterance normalizer has an incompatible dimension.")
            policy = _json(root / "speaker_verification" / "threshold_policy.json")
            if policy.get("selected_model") != selected or policy.get("n_references") != 3:
                raise VoicePackageError("Legacy speaker threshold policy does not match the selected three-reference SVM.")
            threshold = float(policy["models"][selected]["global_threshold"])
            if not np.isfinite(threshold):
                raise VoicePackageError("Legacy speaker global validation threshold is not finite.")
        else:
            # The application uses this class only as a Whisper command adapter.
            # Do not load the obsolete MFCC extractor, SVM, normalizer, or threshold.
            cfg, feature_module, model, normalizer, threshold = {}, None, None, {}, float("nan")
        catalog = _json(root / "command_catalog" / "verisense_command_catalog.json")
        if tuple(catalog.keys()) != COMMANDS:
            if set(catalog) != set(COMMANDS):
                raise VoicePackageError("Exported command catalog does not match the five-command contract.")
        runtime = cls(root, feature_module, model, cfg, normalizer, threshold,
                      str(model_meta["model_version"]), COMMANDS)
        if load_command_model:
            try:
                runtime._load_command_runtime()
            except Exception as exc:  # Keep unrelated face/API service available, fail command requests closed.
                runtime.command_error = f"{type(exc).__name__}: {exc}"
        return runtime

    def extract(self, raw: bytes, *, enrollment: bool = False) -> tuple[np.ndarray, dict[str, Any], str]:
        if self.feature_module is None or self.speaker_model is None:
            raise VoicePackageError("The legacy MFCC speaker pipeline is disabled in this application runtime.")
        if not raw:
            raise ValueError("Audio recording is empty.")
        try:
            wave, sample_rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        except Exception as exc:
            raise ValueError("Could not decode audio. Record or upload a WAV/FLAC/OGG clip.") from exc
        if np.ndim(wave) not in (1, 2) or not np.isfinite(wave).all() or sample_rate <= 0:
            raise ValueError("Audio data is malformed or contains non-finite samples.")
        duration = float(len(wave) / int(sample_rate))
        if enrollment and not MIN_CLIP_SECONDS <= duration <= MAX_CLIP_SECONDS:
            raise ValueError("Each enrollment recording must be between 3 and 8 seconds.")
        result = self.feature_module.extract_features_from_array(wave, int(sample_rate), self.feature_config)
        if not result.get("ok") or result.get("features") is None:
            raise ValueError(f"Audio failed the exported speaker preprocessing checks: {result.get('reason') or 'unknown reason'}.")
        quality = dict(result.get("quality") or {})
        quality["recorded_duration_sec"] = duration
        if quality.get("category") == "POOR":
            raise ValueError("Audio quality is too poor for speaker enrollment or verification. Please record again.")
        features = np.asarray(result["features"], dtype=np.float64).reshape(-1)
        if features.shape != (124,) or not np.isfinite(features).all():
            raise ValueError("Exported speaker extractor did not produce 124 finite values.")
        normalized = self.feature_module.normalize_utterance(
            features, np.asarray(self.normalizer["mean"], dtype=np.float64),
            np.asarray(self.normalizer["std"], dtype=np.float64),
        )
        if normalized.shape != (124,) or not np.isfinite(normalized).all():
            raise ValueError("Speaker normalization produced invalid features.")
        return normalized.astype(np.float64), quality, hashlib.sha256(raw).hexdigest()

    def score(self, gallery: np.ndarray, query: np.ndarray) -> dict[str, Any]:
        if self.speaker_model is None:
            raise VoicePackageError("The legacy MFCC speaker pipeline is disabled in this application runtime.")
        refs = np.asarray(gallery, dtype=np.float64)
        probe = np.asarray(query, dtype=np.float64).reshape(-1)
        if refs.shape != (3, 124) or probe.shape != (124,) or not np.isfinite(refs).all() or not np.isfinite(probe).all():
            raise ValueError("Voice gallery must contain exactly three valid 124-value references.")
        scores: list[float] = []
        for reference in refs:
            pair = self.feature_module.make_pair_features(reference, probe)
            if pair.shape != (1, 249):
                raise ValueError("Exported speaker pair constructor returned an incompatible shape.")
            scores.append(float(self.speaker_model.decision_function(pair)[0]))
        mean_score = float(np.mean(scores))
        return {"individual_reference_scores": scores, "mean_score": mean_score,
                "threshold": self.speaker_threshold,
                "decision": "ACCEPTED" if mean_score >= self.speaker_threshold else "REJECTED",
                "score_type": "SVC signed decision margin; not a probability"}

    def _load_command_runtime(self) -> None:
        metadata = _json(self.root / "phrase_commands" / "model_metadata.json")
        emb = _json(self.root / "phrase_commands" / "embedding_config.json")
        bundle_path = self.root / "phrase_commands" / metadata["model_artifact"]
        if hashlib.sha256(bundle_path.read_bytes()).hexdigest() != _hash_for(self.root, "phrase_commands/whisper_tiny_en_svm_bundle.joblib"):
            raise VoicePackageError("Whisper phrase SVM hash does not match package manifest.")
        self.command_module = _load_module(self.root / "integration" / "whisper_command_runtime.py", "verisense_exported_whisper_runtime")
        self.command_runtime = self.command_module.WhisperEmbeddingSVMRecognizer(
            bundle_path, self.root / "phrase_commands" / metadata["encoder_artifact_dir"], device="cpu",
            max_phrase_seconds=float(emb["max_phrase_seconds"]),
        )
        if self.command_runtime.embedding_dim != 768 or self.command_runtime.embedding_dim != int(metadata["embedding_dimension"]):
            raise VoicePackageError("Whisper command embedding dimension mismatch.")

    @property
    def command_ready(self) -> bool:
        return self.command_runtime is not None

    def classify_command(self, raw: bytes) -> dict[str, Any]:
        if not self.command_runtime:
            raise VoicePackageError("Frozen Whisper command runtime is unavailable; install the package runtime dependencies.")
        wave, quality = prepare_command_audio(
            raw, self.root, max_phrase_seconds=float(self.command_runtime.max_phrase_seconds)
        )
        embedding = self.command_runtime.embed_waveform(wave).reshape(1, -1)
        classifier = self.command_runtime.classifier
        margins = np.asarray(classifier.decision_function(embedding))
        if margins.ndim == 1:
            margins = np.column_stack((-margins, margins))
        classes = np.asarray(classifier.classes_).astype(str)
        order = np.argsort(-margins[0])
        candidate = str(classes[int(order[0])])
        if candidate not in (*COMMANDS, "UNKNOWN_PHRASE"):
            raise VoicePackageError("Phrase estimator emitted a command outside the exported class list.")
        return {"candidate": candidate, "score": float(margins[0, int(order[0])]),
                "score_type": "SVM one-vs-rest margin; not a probability",
                "open_set_ready": False, "preview_only": True, "quality": quality}


def prepare_command_audio(raw: bytes, root: Path = PACKAGE_ROOT, *,
                          max_phrase_seconds: float = COMMAND_MAX_AUDIO_SECONDS) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode a short command independently of the ECAPA speaker pipeline.

    This path resamples for Whisper, enforces the encoder's 0.25–6 second
    bounds, and measures active speech without applying ECAPA's 2 second trim
    threshold or padding/cropping a command to make it pass.
    """
    if not raw:
        raise ValueError("Command recording is empty. Record a short spoken phrase.")
    try:
        wave, sample_rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception as exc:
        raise ValueError("Could not decode command audio. Upload a valid WAV, FLAC, or OGG recording.") from exc
    if int(sample_rate) <= 0:
        raise ValueError("Command audio has an invalid sample rate.")
    if np.ndim(wave) == 2:
        wave = np.mean(wave, axis=1)
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if not np.isfinite(wave).all():
        raise ValueError("Command audio contains invalid sample values.")
    if int(sample_rate) != COMMAND_SAMPLE_RATE:
        import librosa
        wave = librosa.resample(wave, orig_sr=int(sample_rate), target_sr=COMMAND_SAMPLE_RATE)
        wave = np.asarray(wave, dtype=np.float32)
    duration = wave.size / COMMAND_SAMPLE_RATE
    if duration < COMMAND_MIN_AUDIO_SECONDS:
        raise ValueError("Command audio is too short. Whisper requires at least 0.25 seconds.")
    if duration > max_phrase_seconds:
        raise ValueError(f"Command audio is too long. Record no more than {max_phrase_seconds:g} seconds.")
    quality = _command_quality(wave, root)
    if not quality["ok"]:
        reasons = set(quality["reasons"])
        if reasons.intersection({"insufficient_active_speech", "insufficient_voice_activity", "below_minimum_rms"}):
            raise ValueError("No usable speech detected in the command recording. Speak clearly and record again.")
        raise ValueError("Command audio failed quality checks: " + ", ".join(quality["reasons"]))
    return wave, quality


def _command_quality(wave: np.ndarray, root: Path) -> dict[str, Any]:
    import librosa
    policy = _json(root / "verisense_commands" / "audio_quality_policy.json")
    frame = librosa.feature.rms(y=wave, frame_length=400, hop_length=160)[0]
    db = 20.0 * np.log10(frame + 1e-10)
    active = db >= max(float(policy["vad_floor_dbfs"]), float(np.percentile(db, 95)) - float(policy["vad_relative_db"]))
    flatness = librosa.feature.spectral_flatness(y=wave, n_fft=512, hop_length=160)[0]
    rms_dbfs = float(20.0 * np.log10(np.sqrt(np.mean(np.square(wave, dtype=np.float64))) + 1e-10))
    dynamic = float(np.percentile(db, 90) - np.percentile(db, 20))
    reasons = []
    if float(np.mean(np.abs(wave) >= 0.999)) > float(policy["max_clipping_ratio"]): reasons.append("excessive_clipping")
    if rms_dbfs < float(policy["min_rms_dbfs"]): reasons.append("below_minimum_rms")
    active_speech_seconds = float(active.sum() * 160 / COMMAND_SAMPLE_RATE)
    if active_speech_seconds < max(COMMAND_MIN_ACTIVE_SPEECH_SECONDS, float(policy["phrase_min_active_speech_sec"])): reasons.append("insufficient_active_speech")
    if float(active.mean()) < float(policy["min_active_speech_ratio"]): reasons.append("insufficient_voice_activity")
    if dynamic < float(policy["min_energy_dynamic_range_proxy_db"]): reasons.append("insufficient_speech_dynamics")
    if float(np.median(flatness)) > float(policy["max_median_spectral_flatness"]): reasons.append("noise_like_spectrum")
    return {"ok": not reasons, "reasons": reasons, "rms_dbfs": rms_dbfs,
            "active_speech_sec": active_speech_seconds,
            "active_speech_ratio": float(active.mean()), "energy_dynamic_range_proxy_db": dynamic,
            "median_spectral_flatness": float(np.median(flatness))}


def _hash_for(root: Path, relative: str) -> str:
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            if name.strip() == relative:
                return digest
    raise VoicePackageError(f"Package manifest has no entry for {relative}.")


def private_gallery_root() -> Path:
    return Path(config.DATA_DIR) / "private_voice_galleries"


def _user_gallery_path(user_id: str) -> Path:
    safe = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
    return private_gallery_root() / safe / "gallery.npz"


def save_gallery(user_id: str, features: np.ndarray) -> Path:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.shape != (3, 124) or not np.isfinite(matrix).all():
        raise ValueError("Only three finite speaker feature vectors can be stored.")
    user_root = _user_gallery_path(user_id).parent
    path = user_root / f"gallery_{secrets.token_hex(12)}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, features=matrix)
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_gallery(path: str | Path) -> np.ndarray:
    root = private_gallery_root().resolve()
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("The private speaker gallery is missing or outside its protected storage area.")
    with np.load(resolved, allow_pickle=False) as archive:
        matrix = np.asarray(archive["features"], dtype=np.float64)
    if matrix.shape != (3, 124) or not np.isfinite(matrix).all():
        raise ValueError("The stored speaker gallery is corrupted or incompatible.")
    return matrix

"""Extract frozen VeriSense ECAPA embeddings from an explicit WAV manifest.

Run this script with the dedicated .venv-ecapa interpreter. It uses the
application's packaged ECAPA preprocessing/runtime and writes no raw audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON list of {stem, path, sha256} WAV rows")
    parser.add_argument("--output", type=Path, required=True, help="New NPZ destination")
    parser.add_argument("--metadata", type=Path, required=True, help="New JSON sidecar destination")
    parser.add_argument("--runtime-cache", type=Path, required=True, help="Isolated non-production SpeechBrain cache")
    args = parser.parse_args()
    if args.output.exists() or args.metadata.exists():
        parser.error("Refusing to overwrite an existing ECAPA feature cache")
    os.environ["VERISENSE_DATA_DIR"] = str(args.runtime_cache.resolve())
    args.runtime_cache.mkdir(parents=True, exist_ok=True)

    from app.services.voice.ecapa_runtime import IntegratedVoiceRuntime, verify_ecapa_package

    checked = verify_ecapa_package()
    runtime = IntegratedVoiceRuntime.load(load_command_model=False)
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        parser.error("Input manifest must be a JSON list")
    vectors: list[np.ndarray] = []
    successful: list[dict] = []
    failures: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        stem = str(row.get("stem", ""))
        path = Path(row.get("path", "")).resolve()
        if not stem or stem in seen:
            raise ValueError(f"Missing or duplicate WAV stem in manifest: {stem!r}")
        seen.add(stem)
        if not path.is_file():
            failures.append({"stem": stem, "reason": "audio_file_missing"})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row.get("sha256"):
            failures.append({"stem": stem, "reason": "audio_source_hash_changed"})
            continue
        try:
            embedding, quality, extracted_hash = runtime.extract(path.read_bytes())
            embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if embedding.shape != (192,) or not np.isfinite(embedding).all():
                raise ValueError("invalid_ecapa_embedding_dimension_or_values")
            vectors.append(embedding)
            successful.append({"stem": stem, "source_sha256": digest,
                               "extractor_sha256": extracted_hash,
                               "quality": quality})
        except Exception as exc:
            failures.append({"stem": stem, "reason": f"{type(exc).__name__}:{str(exc)[:240]}"})

    embeddings = np.stack(vectors).astype(np.float32) if vectors else np.empty((0, 192), dtype=np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, prefix=args.output.stem + "-", suffix=".npz", delete=False) as f:
        temp_npz = Path(f.name)
    try:
        np.savez_compressed(temp_npz, stems=np.asarray([r["stem"] for r in successful], dtype=str),
                            embeddings=embeddings)
        os.replace(temp_npz, args.output)
    finally:
        temp_npz.unlink(missing_ok=True)
    metadata = {
        "status": "EXTRACTION_COMPLETE", "model_version": runtime.manifest["model_version"],
        "encoder": runtime.manifest["encoder"], "encoder_sha256": runtime.manifest["encoder_sha256"],
        "package_file_sha256": checked, "feature_config_id": runtime.feature_config_id,
        "embedding_dimension": 192, "input_count": len(rows),
        "success_count": len(successful), "failure_count": len(failures),
        "successes": successful, "failures": failures,
    }
    _atomic_json(args.metadata, metadata)
    print(json.dumps({k: metadata[k] for k in ("status", "model_version", "encoder_sha256", "feature_config_id",
                                                "embedding_dimension", "input_count", "success_count", "failure_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

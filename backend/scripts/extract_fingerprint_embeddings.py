"""Extract a disk-backed feature cache with the frozen official DeepPrint encoder."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.fingerprint.deepprint.encoder import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    EMBEDDING_DIM,
    OFFICIAL_SOURCE_COMMIT,
    PREPROCESSING_VERSION,
    FrozenDeepPrintEncoder,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_manifest(manifest_path: Path, dataset_root: Path, output_path: Path,
                     checkpoint: Path = DEFAULT_CHECKPOINT) -> dict:
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The curated sample manifest is empty.")
    checkpoint_hash = sha256_file(checkpoint)
    encoder = FrozenDeepPrintEncoder(checkpoint)
    embeddings: dict[str, np.ndarray] = {}
    output_rows = []
    started = time.perf_counter()
    for index, row in enumerate(rows):
        item = dict(row)
        relative = Path(row["image_path"])
        image_path = (dataset_root / relative).resolve()
        if not image_path.is_relative_to(dataset_root.resolve()):
            item.update(extraction_status="failed", extraction_reason="path_outside_dataset", readable="false")
        elif row.get("duplicate_of"):
            item.update(extraction_status="excluded", extraction_reason="duplicate_content", readable="false")
        elif row.get("readable", "true").lower() not in {"true", "1"}:
            item.update(extraction_status="failed", extraction_reason=row.get("readability_reason") or "unreadable", readable="false")
        elif not row.get("fingerprint_identity"):
            item.update(extraction_status="failed", extraction_reason="missing_curated_fingerprint_identity", readable="false")
        else:
            raw = image_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if row.get("sha256") and digest != row["sha256"]:
                item.update(extraction_status="failed", extraction_reason="source_sha256_mismatch", readable="false")
            else:
                try:
                    vector = encoder.encode_bytes(raw)
                    embeddings[row["sample_id"]] = vector
                    item.update(extraction_status="success", extraction_reason="", embedding_dimension=str(vector.size),
                                readable="true", source_sha256=digest)
                except Exception as exc:
                    item.update(extraction_status="failed", extraction_reason=f"{type(exc).__name__}: {exc}", readable="false")
        output_rows.append(item)
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print(f"DeepPrint extraction {index + 1}/{len(rows)}; successful={len(embeddings)}; elapsed={time.perf_counter()-started:.1f}s", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = output_path.with_suffix(".npz")
    np.savez_compressed(cache_path, **embeddings)
    manifest_out = output_path.with_suffix(".manifest.csv")
    fields = list(dict.fromkeys(key for row in output_rows for key in row))
    with manifest_out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    metadata = {
        "checkpoint_path": str(checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "official_repository": "https://github.com/tim-rohwedder/fixed-length-fingerprint-extractors",
        "official_commit": OFFICIAL_SOURCE_COMMIT, "model_variant": "DeepPrint_TexMinu_512",
        "embedding_contract": "concatenate independently L2-normalized texture(256) and minutiae(256) outputs",
        "embedding_dimension": EMBEDDING_DIM, "preprocessing_version": PREPROCESSING_VERSION,
        "rows": len(output_rows), "successful": sum(r.get("extraction_status") == "success" for r in output_rows),
        "failed_or_excluded": sum(r.get("extraction_status") != "success" for r in output_rows),
        "embedding_cache": str(cache_path.resolve()), "manifest": str(manifest_out.resolve()),
    }
    output_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Image inventory with curated identity labels")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output .npy descriptor matrix")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    print(json.dumps(extract_manifest(args.manifest, args.dataset_root, args.out, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()

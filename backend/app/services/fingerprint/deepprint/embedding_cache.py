"""Atomic disk-backed cache for embeddings produced by a verified encoder."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


class EmbeddingCache:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(source_sha256: str, model_sha256: str, preprocessing_version: str) -> str:
        payload = f"{source_sha256}:{model_sha256}:{preprocessing_version}".encode()
        return hashlib.sha256(payload).hexdigest()

    def get(self, *, source_sha256: str, model_sha256: str, preprocessing_version: str):
        key = self._key(source_sha256, model_sha256, preprocessing_version)
        meta_path, vector_path = self.root / f"{key}.json", self.root / f"{key}.npy"
        if not meta_path.is_file() or not vector_path.is_file():
            return None
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        vector = np.load(vector_path, allow_pickle=False)
        if metadata.get("embedding_sha256") != hashlib.sha256(vector.tobytes()).hexdigest():
            raise ValueError("Cached embedding checksum mismatch.")
        if metadata.get("embedding_dimension") != vector.size or vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError("Cached embedding dimension or values are invalid.")
        return vector.astype(np.float32, copy=False)

    def put(self, vector: np.ndarray, *, source_sha256: str, model_sha256: str,
            preprocessing_version: str, fingerprint_identity: str | None, dataset_name: str):
        value = np.asarray(vector, dtype=np.float32).reshape(-1)
        if not value.size or not np.isfinite(value).all():
            raise ValueError("Only non-empty finite embeddings can be cached.")
        key = self._key(source_sha256, model_sha256, preprocessing_version)
        vector_path, metadata_path = self.root / f"{key}.npy", self.root / f"{key}.json"
        with tempfile.NamedTemporaryFile(dir=self.root, suffix=".npy.tmp", delete=False) as stream:
            temp_vector = Path(stream.name)
        try:
            with temp_vector.open("wb") as stream:
                np.save(stream, value, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_vector, vector_path)
            metadata = {"source_sha256": source_sha256, "fingerprint_identity": fingerprint_identity,
                        "dataset_name": dataset_name, "model_sha256": model_sha256,
                        "preprocessing_version": preprocessing_version,
                        "embedding_dimension": int(value.size),
                        "embedding_sha256": hashlib.sha256(value.tobytes()).hexdigest()}
            temp_meta = metadata_path.with_suffix(".json.tmp")
            temp_meta.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
            os.replace(temp_meta, metadata_path)
        finally:
            temp_vector.unlink(missing_ok=True)
        return metadata

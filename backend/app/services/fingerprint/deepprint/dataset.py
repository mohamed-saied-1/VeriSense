"""Fingerprint dataset inventory and subject-disjoint split helpers."""
from __future__ import annotations

import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import cv2

IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".wsq"}


def inventory_images(root: Path) -> list[dict]:
    """Inventory actual files; identity labels are never inferred from names."""
    root = Path(root).resolve()
    rows = []
    if not root.exists():
        return rows
    seen: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        wsq = path.suffix.lower() == ".wsq"
        image = cv2.imdecode(__import__("numpy").frombuffer(raw, dtype="uint8"), cv2.IMREAD_UNCHANGED) if not wsq else None
        duplicate_of = seen.get(digest)
        seen.setdefault(digest, path.relative_to(root).as_posix())
        rows.append({"sample_id": digest, "image_path": path.relative_to(root).as_posix(), "file_size_bytes": len(raw),
                     "sha256": digest, "readable": image is not None,
                     "readability_reason": "wsq_decoder_unavailable" if wsq else (None if image is not None else "unreadable_or_corrupt"),
                     "width": int(image.shape[1]) if image is not None else None,
                     "height": int(image.shape[0]) if image is not None else None,
                     "format": path.suffix.lower(), "duplicate_of": duplicate_of,
                     "subject_id": None, "finger_id": None, "impression_id": None, "fingerprint_identity": None,
                     "dataset_name": root.name, "sensor_type": None})
    return rows


def attach_labels(rows: list[dict], labels_csv: Path) -> list[dict]:
    """Attach curated labels from CSV with image_path,subject_id,finger_id,impression_id."""
    with Path(labels_csv).open(newline="", encoding="utf-8-sig") as stream:
        labels = {row["image_path"]: row for row in csv.DictReader(stream)}
    output = []
    for original in rows:
        row = dict(original)
        label = labels.get(row["image_path"], {})
        row.update({key: label.get(key) or None for key in ("subject_id", "finger_id", "impression_id", "sensor_type")})
        if row["subject_id"] and row["finger_id"]:
            row["fingerprint_identity"] = f"{row['subject_id']}::{row['finger_id']}"
        output.append(row)
    return output


def split_subjects(rows: Iterable[dict], seed: int = 20261112, fractions=(0.6, 0.2, 0.2)) -> dict:
    if len(fractions) != 3 or any(x <= 0 for x in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("Provide positive train/validation/test fractions that sum to 1.")
    subjects = sorted({r.get("subject_id") for r in rows if r.get("subject_id")})
    if len(subjects) < 3:
        raise ValueError("At least three labelled subjects are required for disjoint partitions.")
    random.Random(seed).shuffle(subjects)
    n_train = max(1, int(len(subjects) * fractions[0]))
    n_validation = max(1, int(len(subjects) * fractions[1]))
    if n_train + n_validation >= len(subjects):
        n_train = len(subjects) - 2
        n_validation = 1
    groups = {"train": subjects[:n_train], "validation": subjects[n_train:n_train+n_validation], "test": subjects[n_train+n_validation:]}
    if set(groups["train"]) & set(groups["validation"]) or set(groups["train"]) & set(groups["test"]) or set(groups["validation"]) & set(groups["test"]):
        raise RuntimeError("Subject leakage detected.")
    return {"seed": seed, "subject_ids": groups, "counts": {k: len(v) for k, v in groups.items()}}

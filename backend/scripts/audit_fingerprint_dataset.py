"""Inventory fingerprint images and attach only operator-curated labels."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.fingerprint.deepprint.dataset import attach_labels, inventory_images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--labels", type=Path, help="CSV: image_path,subject_id,finger_id,impression_id[,sensor_type]")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = inventory_images(args.dataset)
    if args.labels:
        rows = attach_labels(rows, args.labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["sample_id", "image_path", "file_size_bytes", "sha256", "readable", "readability_reason", "width", "height", "format", "duplicate_of", "subject_id", "finger_id", "impression_id", "fingerprint_identity", "dataset_name", "sensor_type"]
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"root": str(args.dataset.resolve()), "images": len(rows),
               "readable": sum(bool(row["readable"]) for row in rows),
               "duplicates": sum(row["duplicate_of"] is not None for row in rows),
               "missing_subject_label": sum(not row.get("subject_id") for row in rows),
               "identities_with_labels": len({row["fingerprint_identity"] for row in rows if row.get("fingerprint_identity")}),
               "impressions_per_identity": {identity: count for identity, count in sorted(__import__("collections").Counter(
                   row["fingerprint_identity"] for row in rows if row.get("fingerprint_identity") and row["readable"] and not row["duplicate_of"]).items())}}
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

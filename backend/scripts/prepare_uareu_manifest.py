"""Create a curated U.are.U manifest using the archive's own filename README."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def create_labels(dataset: Path, output: Path) -> int:
    readme = next((p for p in dataset.rglob("readme.txt")), None)
    if readme is None:
        raise SystemExit("U.are.U readme.txt is required; refusing to infer labels from filenames without it.")
    text = readme.read_text(encoding="latin-1").lower()
    required = ("person id", "finger id", "number of scan")
    if not all(label in text for label in required):
        raise SystemExit("U.are.U README does not confirm person/finger/scan filename fields; labels were not generated.")
    rows = []
    for image in sorted(dataset.rglob("*.tif")):
        match = re.fullmatch(r"(\d+)_(\d+)_(\d+)\.tif", image.name, re.IGNORECASE)
        if not match:
            raise SystemExit(f"Unexpected image filename under documented U.are.U format: {image.name}")
        person, finger, scan = match.groups()
        rows.append({"image_path": image.relative_to(dataset).as_posix(),
                     "subject_id": person, "finger_id": finger,
                     "impression_id": scan, "sensor_type": "DigitalPersona U.are.U 4000 optical"})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else
                                ["image_path", "subject_id", "finger_id", "impression_id", "sensor_type"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"Wrote {create_labels(args.dataset, args.out)} README-confirmed identity labels to {args.out}")


if __name__ == "__main__":
    main()

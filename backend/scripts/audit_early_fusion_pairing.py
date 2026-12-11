"""Audit paired face/voice research-data readiness without inferring identities.

The tool never opens a production database or private gallery. Face and voice
identity labels are connected only by an explicit reviewed crosswalk CSV.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.services.fusion.dataset_inventory import audit_identity_pairing


def rows(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def digest(path: Path | None) -> str | None:
    if path is None:
        return None
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--face-manifest", type=Path, required=True,
                        help="Manifest with sample_id, identity_id, and optional usable/extraction_status columns.")
    parser.add_argument("--voice-manifest", type=Path,
                        help="Manifest with sample_id and identity_id. Omit only to audit a known missing dataset.")
    parser.add_argument("--identity-crosswalk", type=Path,
                        help="Reviewed CSV: face_identity,voice_identity,canonical_identity,evidence.")
    parser.add_argument("--out", type=Path, required=True,
                        help="New output directory; existing directories are never overwritten.")
    args = parser.parse_args()
    face_rows = rows(args.face_manifest)
    voice_rows = rows(args.voice_manifest)
    mapping = rows(args.identity_crosswalk)
    result = audit_identity_pairing(face_rows, voice_rows, crosswalk=mapping or None)
    result["sources"] = {
        "face_manifest": str(args.face_manifest.resolve()),
        "face_manifest_sha256": digest(args.face_manifest),
        "voice_manifest": str(args.voice_manifest.resolve()) if args.voice_manifest else None,
        "voice_manifest_sha256": digest(args.voice_manifest),
        "identity_crosswalk": str(args.identity_crosswalk.resolve()) if args.identity_crosswalk else None,
        "identity_crosswalk_sha256": digest(args.identity_crosswalk),
        "voice_manifest_available": args.voice_manifest is not None,
        "voice_samples_were_read": bool(args.voice_manifest),
    }
    result["created_utc"] = datetime.now(timezone.utc).isoformat()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "inventory.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for modality, summary in (("face", result["face"]), ("voice", result["voice"])):
        target = out / f"{modality}_identity_counts.csv"
        with target.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["identity_id", "samples", "usable_samples"])
            writer.writeheader()
            for identity, counts in summary["per_identity"].items():
                writer.writerow({"identity_id": identity, **counts})
    if result.get("shared_identities"):
        with (out / "shared_identity_counts.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result["shared_identities"][0]))
            writer.writeheader(); writer.writerows(result["shared_identities"])
    print(json.dumps({
        "status": result["status"],
        "face": {k: result["face"][k] for k in ("identity_count", "sample_count", "usable_sample_count", "unusable_sample_count")},
        "voice": {k: result["voice"][k] for k in ("identity_count", "sample_count", "usable_sample_count", "unusable_sample_count")},
        "identity_mapping_provided": result["identity_mapping_provided"],
        "shared_verified_identity_count": result["shared_verified_identity_count"],
        "eligible_identity_count_minimum_samples_each_modality": result["eligible_identity_count_minimum_samples_each_modality"],
        "usable_same_identity_pair_capacity": result["usable_same_identity_pair_capacity"],
        "same_session_pair_count": result["same_session_pair_count"],
        "reason": result["reason"], "sources": result["sources"]}, indent=2))


if __name__ == "__main__":
    main()

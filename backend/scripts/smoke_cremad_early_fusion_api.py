"""Exercise the real Early Fusion API with paired CREMA-D media and a temporary gallery.

This is an integration smoke test, not a new benchmark. It creates no SQLite
records and never stores uploaded raw media beyond request-scoped temporary files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Completed training/audit run ID")
    parser.add_argument("--actor", help="Training actor to enroll; defaults to first sorted train actor")
    args = parser.parse_args()

    from fastapi.testclient import TestClient
    from app.main import app
    from app.services.fusion import early_fusion_service as service

    run = ROOT / "data" / "experiments" / "early_fusion_cremad" / "training" / args.run_id
    feature_dir = ROOT / "data" / "experiments" / "early_fusion_cremad" / "features" / args.run_id
    repository = ROOT / "data" / "external" / "CREMA-D"
    enrollment = json.loads((run / "enrollment_manifest.json").read_text(encoding="utf-8"))
    refs_by_actor = enrollment["references_by_split"]["train"]
    actor = args.actor or sorted(refs_by_actor)[0]
    if actor not in refs_by_actor:
        parser.error(f"Actor {actor} has no saved training enrollment references")
    with __import__("numpy").load(feature_dir / "paired_features.npz", allow_pickle=False) as z:
        stems, actors = z["stems"].astype(str), z["actor_ids"].astype(str)
    probe_for = {}
    for claimed in (actor, *sorted(a for a in refs_by_actor if a != actor)[:1]):
        probe_for[claimed] = next(stem for stem, owner in zip(stems, actors)
                                  if owner == claimed and stem not in refs_by_actor[claimed])

    previous_gallery = service.GALLERY_DIR
    with tempfile.TemporaryDirectory(prefix="cremad-early-fusion-api-gallery-") as temp_gallery:
        service.GALLERY_DIR = Path(temp_gallery)
        try:
            client = TestClient(app)
            status = client.get("/api/early-fusion/status")
            if status.status_code != 200 or status.json().get("status") != "READY":
                raise RuntimeError(f"API status failed: {status.status_code} {status.text}")
            upload_files = []
            for index, stem in enumerate(refs_by_actor[actor], 1):
                upload_files.append((f"face_reference_{index}",
                    (stem + ".flv", (repository / "VideoFlash" / (stem + ".flv")).read_bytes(), "video/x-flv")))
                upload_files.append((f"voice_reference_{index}",
                    (stem + ".wav", (repository / "AudioWAV" / (stem + ".wav")).read_bytes(), "audio/wav")))
            enrolled = client.post("/api/early-fusion/enroll", data={"consent": "true"}, files=upload_files)
            if enrolled.status_code != 200:
                raise RuntimeError(f"Real API enrollment failed: {enrolled.status_code} {enrolled.text}")
            session_id = enrolled.json()["enrollment_session_id"]
            results = {}
            for label, probe_actor in (("genuine", actor),
                                       ("impostor", next(a for a in probe_for if a != actor))):
                stem = probe_for[probe_actor]
                files = [
                    ("face_probe", (stem + ".flv", (repository / "VideoFlash" / (stem + ".flv")).read_bytes(), "video/x-flv")),
                    ("voice_probe", (stem + ".wav", (repository / "AudioWAV" / (stem + ".wav")).read_bytes(), "audio/wav")),
                ]
                response = client.post("/api/early-fusion/verify",
                    data={"enrollment_session_id": session_id}, files=files)
                if response.status_code != 200:
                    raise RuntimeError(f"Real API {label} request failed: {response.status_code} {response.text}")
                body = response.json()
                results[label] = {"probe_stem": stem, "probe_actor_id": probe_actor,
                    "score": body["score"], "threshold": body["threshold"],
                    "decision": body["decision"], "model": body["model"]}
            print(json.dumps({"status": "REAL_API_SMOKE_PASSED", "model_status": status.json(),
                "enrollment_reference_stems": refs_by_actor[actor], "reference_count": enrolled.json()["reference_count"],
                "gallery_persisted_after_test": False, "sqlite_used": False, "raw_uploads_retained": False,
                "results": results}, indent=2))
        finally:
            service.GALLERY_DIR = previous_gallery
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

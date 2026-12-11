"""Fresh-process API check of the production active threshold using temp storage."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np
from fastapi.testclient import TestClient
from app import database, main, model_registry


def run() -> dict:
    active = model_registry.load_active_face_model()
    if active["model_id"] != "lfw_face_combined_svm" or active["threshold"] != 0.57:
        raise RuntimeError("Fresh process did not load the expected active LFW threshold override.")
    artifact_path = model_registry.DATA_DIR / active["registry_metadata"]["artifact_path"]
    artifact_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="active-threshold-api-", dir=ROOT) as temp_name:
        temp = Path(temp_name)
        database.DB_PATH = temp / "temporary.sqlite3"
        main.SAMPLE_DIR = temp / "samples"
        main.extract_features = lambda modality, raw, profile: (
            np.ones(8110, dtype=np.float32), {"feature_profile": profile, "feature_dimension": 8110}
        )
        scores = iter((0.569999, 0.57))
        def score_gallery(_model, references, _probe):
            score = next(scores)
            return ([{"sample_id": ref["sample_id"], "session_id": ref["session_id"], "score": score}
                     for ref in references], score)
        main.score_gallery = score_gallery

        with TestClient(main.app) as client:
            created = client.post("/api/users", json={"user_id": "active-threshold-check",
                "display_name": "Temporary threshold fixture", "consent": True})
            if created.status_code != 201:
                raise RuntimeError(created.text)
            for index in range(3):
                sample = temp / "samples" / f"ref-{index}.bin"
                sample.parent.mkdir(parents=True, exist_ok=True)
                sample.write_bytes(bytes((index + 1, 81)))
                with database.connect() as db:
                    db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?)",
                        (f"ref-{index}", "active-threshold-check", "face", "s1", main.now(),
                         str(sample), json.dumps({"enrollment_role": "reference"})))
            outcomes = []
            for filename in ("below.jpg", "at.jpg"):
                response = client.post("/api/verify/face",
                    data={"user_id": "active-threshold-check", "algorithm": "svm",
                          "capture_source": "Upload Image"},
                    files={"file": (filename, b"temporary probe", "image/jpeg")})
                if response.status_code != 200:
                    raise RuntimeError(response.text)
                value = response.json()
                outcomes.append({"score": value["mean_score"], "threshold": value["threshold"],
                    "decision": value["decision"], "model_id": value["model_id"]})
        if outcomes[0]["decision"] != "REJECTED" or outcomes[1]["decision"] != "ACCEPTED":
            raise RuntimeError(f"Unexpected threshold boundary decisions: {outcomes}")
    if hashlib.sha256(artifact_path.read_bytes()).hexdigest() != artifact_hash:
        raise RuntimeError("Active model artifact hash changed during the API check.")
    return {"fresh_process_model_id": active["model_id"], "active_threshold": active["threshold"],
            "api_outcomes": outcomes, "artifact_hash_unchanged": True,
            "production_database_touched": False}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

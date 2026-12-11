"""Run real pretrained-checkpoint + trained-SVM API smoke trials in temp storage."""
from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    dataset = args.dataset.resolve()
    with (experiment / "embeddings.manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        manifest_rows = list(csv.DictReader(stream))
    samples = {row["sample_id"]: dataset / row["image_path"] for row in manifest_rows}
    with (experiment / "modeling" / "test_trials.csv").open(newline="", encoding="utf-8-sig") as stream:
        trial_rows = list(csv.DictReader(stream))
    by_query: dict[str, list[dict]] = {}
    for row in trial_rows:
        by_query.setdefault(row["query_sample_id"], []).append(row)
    pair = next((
        (next(row for row in rows if row["label"] == "1" and row["accepted"] == "1"),
         next(row for row in rows if row["label"] == "0" and row["accepted"] == "0"))
        for rows in by_query.values()
        if any(row["label"] == "1" and row["accepted"] == "1" for row in rows)
        and any(row["label"] == "0" and row["accepted"] == "0" for row in rows)
    ), None)
    if pair is None:
        raise SystemExit("No same-query genuine ACCEPTED and impostor REJECTED test pair exists for API smoke.")
    genuine, impostor = pair
    # Initialize the real application against an isolated temporary database and gallery root.
    with tempfile.TemporaryDirectory(prefix="verisense-deepprint-api-") as temp:
        os.environ["VERISENSE_DATA_DIR"] = str(Path(temp) / "data")
        from app.main import app
        from app.sqlite_storage import connect
        with TestClient(app) as client:
            with connect() as db:
                for user_id in ("deepprint-smoke-genuine", "deepprint-smoke-impostor"):
                    db.execute("INSERT INTO participants VALUES(?,?,?,?)",
                               (user_id, user_id, 1, "2026-11-12T00:00:00Z"))
            def upload_gallery(user_id: str, row: dict):
                ids = row["reference_sample_ids"].split("|")
                response = client.post("/api/fingerprint/deepprint/enrollment",
                    data={"user_id": user_id, "consent": "true"},
                    files={f"reference_{i+1}": (samples[sample_id].name, samples[sample_id].read_bytes(), "image/tiff")
                           for i, sample_id in enumerate(ids)})
                if response.status_code != 200:
                    raise RuntimeError(f"Real enrollment API failed: {response.status_code} {response.text}")
                return response.json()
            genuine_enrollment = upload_gallery("deepprint-smoke-genuine", genuine)
            impostor_enrollment = upload_gallery("deepprint-smoke-impostor", impostor)
            probe = samples[genuine["query_sample_id"]]
            genuine_response = client.post("/api/fingerprint/deepprint/verify",
                data={"user_id": "deepprint-smoke-genuine"},
                files={"file": (probe.name, probe.read_bytes(), "image/tiff")})
            impostor_response = client.post("/api/fingerprint/deepprint/verify",
                data={"user_id": "deepprint-smoke-impostor"},
                files={"file": (probe.name, probe.read_bytes(), "image/tiff")})
            if genuine_response.status_code != 200 or impostor_response.status_code != 200:
                raise RuntimeError(f"Real verify API failed: genuine={genuine_response.status_code} {genuine_response.text}; impostor={impostor_response.status_code} {impostor_response.text}")
            genuine_data, impostor_data = genuine_response.json(), impostor_response.json()
            result = {"mode": "real local DeepPrint encoder + SVM; temporary SQLite and galleries",
                      "same_test_query_sample_id": genuine["query_sample_id"],
                      "genuine_gallery": genuine["claimed_fingerprint_identity"],
                      "genuine_enrollment": genuine_enrollment,
                      "genuine_api_decision": genuine_data["decision"],
                      "genuine_score": genuine_data["score"],
                      "genuine_expected_saved_decision": genuine["accepted"] == "1",
                      "impostor_claim_gallery": impostor["claimed_fingerprint_identity"],
                      "impostor_enrollment": impostor_enrollment,
                      "impostor_api_decision": impostor_data["decision"],
                      "impostor_score": impostor_data["score"],
                      "impostor_expected_saved_decision": impostor["accepted"] == "1",
                      "threshold": genuine_data["threshold"],
                      "temp_database_and_feature_galleries": True}
            print(json.dumps(result, indent=2))
            expected_genuine = "ACCEPTED" if genuine["accepted"] == "1" else "REJECTED"
            expected_impostor = "ACCEPTED" if impostor["accepted"] == "1" else "REJECTED"
            if genuine_data["decision"] != expected_genuine or impostor_data["decision"] != expected_impostor:
                raise SystemExit("API decisions differ from saved model trial outputs.")


if __name__ == "__main__":
    main()

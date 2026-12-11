"""Isolated actual-LFW API smoke test for the versioned face-model registry."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient
from app import database, main, model_registry as registry


def main_run() -> dict:
    run = ROOT / "data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z"
    dataset = ROOT / "datasets/face/LFW"
    manifest = {}
    with (run / "sample_manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["usable"].lower() == "true":
                manifest[row["sample_id"]] = row
    trials = list(csv.DictReader((run / "validation_trials_combined_svm.csv").open(encoding="utf-8", newline="")))
    checked = registry.validate_face_artifact(registry.LFW_SOURCE_ARTIFACT)
    threshold = checked["threshold"]

    # Select two identities with an accepted genuine enrollment consistency trial,
    # plus a different query probe for each identity. All files are real LFW inputs.
    chosen = {}
    for row in trials:
        if row["label"] != "1" or float(row["score"]) < threshold:
            continue
        subject = row["actual_subject_id"]
        if subject in chosen:
            continue
        refs = json.loads(row["reference_sample_ids"])
        probe = row["query_sample_id"]
        other = next((candidate for candidate in trials
            if candidate["label"] == "1" and candidate["actual_subject_id"] == subject
            and candidate["query_sample_id"] != probe
            and float(candidate["score"]) >= threshold
            and candidate["query_sample_id"] not in refs), None)
        if other is None:
            continue
        chosen[subject] = {"refs": refs, "consistency": probe, "query": other["query_sample_id"]}
        if len(chosen) == 2:
            break
    if len(chosen) != 2:
        raise RuntimeError("Could not find two LFW identities with valid accepted enrollment fixtures.")

    paths = {sid: dataset / manifest[sid]["relative_path"] for item in chosen.values()
             for sid in item["refs"] + [item["consistency"], item["query"]]}
    for sid, path in paths.items():
        if not path.is_file():
            raise RuntimeError(f"LFW smoke input is missing: {sid} at {path}")

    before_lfw = hashlib.sha256(registry.LFW_SOURCE_ARTIFACT.read_bytes()).hexdigest()
    before_orl = hashlib.sha256(registry.ORL_SOURCE_ARTIFACT.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="lfw-api-smoke-", dir=ROOT) as temp_name:
        temp = Path(temp_name)
        data = temp / "data"
        models = data / "models"
        deployments = models / "deployments"
        source_lfw = data / "experiments/lfw/combined_svm.joblib"
        orl_path = deployments / "orl.joblib"
        source_lfw.parent.mkdir(parents=True)
        deployments.mkdir(parents=True)
        shutil.copyfile(registry.LFW_SOURCE_ARTIFACT, source_lfw)
        shutil.copyfile(registry.ORL_SOURCE_ARTIFACT, orl_path)
        lfw_hash = hashlib.sha256(source_lfw.read_bytes()).hexdigest()
        orl_hash = hashlib.sha256(orl_path.read_bytes()).hexdigest()
        catalog = deployments / "face_models.json"
        pointer = models / "active_face_model.json"
        catalog.write_text(json.dumps({"schema_version": 1, "models": {
            registry.ORL_MODEL_ID: {"model_id": registry.ORL_MODEL_ID,
                "model_version": "isolated-orl", "status": "Active",
                "artifact_path": "models/deployments/orl.joblib", "sha256": orl_hash,
                "feature_profile": "improved_v2", "decision_protocol": "gallery_mean_v1",
                "threshold": 0.4753581686720394}
        }}), encoding="utf-8")
        pointer.write_text(json.dumps({"schema_version": 1,
            "active_face_model_id": registry.ORL_MODEL_ID,
            "previous_face_model_id": None}), encoding="utf-8")

        registry.DATA_DIR = data
        registry.MODEL_DIR = models
        registry.DEPLOYMENT_DIR = deployments
        registry.FACE_CATALOG_PATH = catalog
        registry.ACTIVE_FACE_REGISTRY_PATH = pointer
        database.DB_PATH = temp / "verisense.sqlite3"
        main.SAMPLE_DIR = temp / "samples"
        registry.register_lfw_candidate(source_lfw, model_dir=models, data_dir=data, catalog_path=catalog)
        registry.activate_face_model(registry.LFW_MODEL_ID)

        results = {}
        with TestClient(main.app) as client:
            for index, (subject, allocation) in enumerate(chosen.items(), 1):
                user_id = f"lfw-smoke-{index}"
                created = client.post("/api/users", json={"user_id": user_id,
                    "display_name": f"LFW isolated subject {index}", "consent": True})
                if created.status_code != 201:
                    raise RuntimeError(f"Temporary participant creation failed: {created.text}")
                upload = [(f"reference_{n}", (f"{sid}.jpg", paths[sid].read_bytes(), "image/jpeg"))
                          for n, sid in enumerate(allocation["refs"], 1)]
                upload.append(("consistency_probe", ("consistency.jpg",
                    paths[allocation["consistency"]].read_bytes(), "image/jpeg")))
                enrolled = client.post("/api/enrollment/face", data={"user_id": user_id}, files=upload)
                if enrolled.status_code != 200 or not enrolled.json().get("stored"):
                    raise RuntimeError(f"Actual LFW enrollment smoke failed for {subject}: {enrolled.text}")
                response = client.post("/api/verify/face",
                    data={"user_id": user_id, "algorithm": "svm", "capture_source": "Upload Image"},
                    files={"file": ("query.jpg", paths[allocation["query"]].read_bytes(), "image/jpeg")})
                if response.status_code != 200:
                    raise RuntimeError(f"Actual LFW genuine verification request failed: {response.text}")
                results[f"genuine_{index}"] = response.json()

            # Exercise the same backend route and multipart contract used by the
            # automatic camera component. The bytes remain a dataset image here;
            # this does not claim physical webcam capture.
            camera_contract = client.post("/api/verify/face",
                data={"user_id": "lfw-smoke-2", "algorithm": "svm", "capture_source": "Live Camera"},
                files={"file": ("camera-contract.jpg", paths[chosen[list(chosen)[1]]["query"]].read_bytes(), "image/jpeg")})
            if camera_contract.status_code != 200 or camera_contract.json().get("capture_source") != "Live Camera":
                raise RuntimeError(f"Live-camera multipart API contract failed: {camera_contract.text}")
            results["live_camera_api_contract"] = camera_contract.json()

            ids = list(chosen)
            response = client.post("/api/verify/face",
                data={"user_id": "lfw-smoke-1", "algorithm": "svm", "capture_source": "Upload Image"},
                files={"file": ("impostor.jpg", paths[chosen[ids[1]]["query"]].read_bytes(), "image/jpeg")})
            if response.status_code != 200:
                raise RuntimeError(f"Actual LFW impostor claim request failed: {response.text}")
            results["impostor_claim"] = response.json()

        # A second client context simulates backend restart and resolves the active artifact again.
        loaded_after_restart = registry.load_active_face_model()
        summarized = {key: {"decision": value["decision"], "mean_score": value["mean_score"],
            "threshold": value["threshold"], "gallery_size": value["gallery_size"],
            "capture_source": value["capture_source"],
            "reference_sample_ids": value["reference_sample_ids"],
            "individual_reference_scores": [score["score"] for score in value["individual_reference_scores"]],
            "claimed_user_id": value["claimed_user_id"]} for key, value in results.items()}
        return {"active_model_id": loaded_after_restart["model_id"],
            "active_threshold": loaded_after_restart["threshold"],
            "participants": list(chosen), "results": summarized,
            "temp_database_exists": database.DB_PATH.is_file(),
            "source_lfw_unchanged": hashlib.sha256(registry.LFW_SOURCE_ARTIFACT.read_bytes()).hexdigest() == before_lfw,
            "source_orl_unchanged": hashlib.sha256(registry.ORL_SOURCE_ARTIFACT.read_bytes()).hexdigest() == before_orl,
            "deployment_hashes_match": lfw_hash == next(e["sha256"] for e in json.loads(catalog.read_text())["models"].values() if e["model_id"] == registry.LFW_MODEL_ID)
                and hashlib.sha256((data / json.loads(catalog.read_text())["models"][registry.LFW_MODEL_ID]["artifact_path"]).read_bytes()).hexdigest() == lfw_hash}


if __name__ == "__main__":
    output = main_run()
    print(json.dumps(output, indent=2, sort_keys=True))

"""Run real DeepPrint API scenarios against temporary DB/gallery storage.

Uses the existing frozen checkpoint, trained SVM, fixed threshold, documented
U.are.U labels, and saved person-disjoint test allocation. No model fitting or
production database access occurs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def trial_for(rows: list[dict[str, str]], condition, prefer: str | None = None) -> dict[str, str]:
    matches = [row for row in rows if condition(row)]
    if prefer is not None:
        preferred = [row for row in matches if row["accepted"] == prefer]
        if preferred:
            return preferred[0]
    if not matches:
        raise RuntimeError("The saved held-out test allocation does not support a required scenario.")
    return matches[0]


def png(array: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise RuntimeError("Could not encode an invalid-image fixture.")
    return encoded.tobytes()


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    experiment = repo / "data" / "experiments" / "fingerprint" / "deepprint_uareu_20261112T102548Z"
    dataset = repo / "data" / "experiments" / "fingerprint" / "raw" / "UareU_sample_DB"
    model_metadata = json.loads((repo / "backend" / "ml_artifacts" / "VeriSense_Fingerprint" / "manifests" / "model_manifest.json").read_text(encoding="utf-8"))
    sample_rows = read_rows(experiment / "embeddings.manifest.csv")
    samples = {row["sample_id"]: dataset / row["image_path"] for row in sample_rows}
    sample_metadata = {row["sample_id"]: row for row in sample_rows}
    trials = read_rows(experiment / "modeling" / "test_trials.csv")

    genuine = trial_for(trials, lambda r: r["label"] == "1" and r["actual_fingerprint_identity"] == r["claimed_fingerprint_identity"])
    same_person_different_finger = trial_for(
        trials,
        lambda r: r["label"] == "0" and r["actual_subject_id"] == r["claimed_subject_id"]
        and r["actual_fingerprint_identity"] != r["claimed_fingerprint_identity"],
        prefer="0",
    )
    different_person = trial_for(
        trials,
        lambda r: r["label"] == "0" and r["actual_subject_id"] != r["claimed_subject_id"],
        prefer="0",
    )
    for trial in (genuine, same_person_different_finger, different_person):
        refs = trial["reference_sample_ids"].split("|")
        if len(refs) != 4 or len(set(refs)) != 4 or trial["query_sample_id"] in refs:
            raise AssertionError("Saved evaluation trial has invalid reference/probe separation.")
        if any(sample_metadata[sample_id]["fingerprint_identity"] != trial["claimed_fingerprint_identity"]
               for sample_id in refs):
            raise AssertionError("Claim references do not belong to the claimed finger identity.")
        actual = sample_metadata[trial["query_sample_id"]]
        if actual["fingerprint_identity"] != trial["actual_fingerprint_identity"] or actual["subject_id"] != trial["actual_subject_id"]:
            raise AssertionError("Trial ground truth does not match the documented dataset labels.")
        if int(trial["label"]) != int(trial["actual_fingerprint_identity"] == trial["claimed_fingerprint_identity"]):
            raise AssertionError("Trial label does not match the documented finger identity relationship.")

    # Set the application data directory before importing config/app. Everything
    # created by the API remains beneath this TemporaryDirectory.
    with tempfile.TemporaryDirectory(prefix="verisense-deepprint-campaign-") as temporary:
        os.environ["VERISENSE_DATA_DIR"] = str(Path(temporary) / "data")
        from app.main import app
        import app.api.routes.fingerprint_deepprint as route
        from app.sqlite_storage import connect

        root = Path(temporary) / "data" / "private_deepprint_galleries"
        with TestClient(app) as client:
            status = client.get("/api/fingerprint/deepprint/status")
            if status.status_code != 200 or not status.json().get("available"):
                raise RuntimeError(f"Real model status unavailable: {status.status_code} {status.text}")
            for user_id in ("campaign_genuine", "campaign_same_person", "campaign_different_person", "campaign_replace"):
                with connect() as db:
                    db.execute("INSERT INTO participants VALUES(?,?,?,?)",
                               (user_id, user_id, 1, "2026-11-16T00:00:00Z"))

            def enroll(user_id: str, row: dict[str, str], refs_override: list[str] | None = None) -> dict[str, Any]:
                ref_ids = refs_override or row["reference_sample_ids"].split("|")
                response = client.post("/api/fingerprint/deepprint/enrollment",
                    data={"user_id": user_id, "consent": "true"},
                    files={f"reference_{index+1}": (samples[sample_id].name, samples[sample_id].read_bytes(), "image/tiff")
                           for index, sample_id in enumerate(ref_ids)})
                if response.status_code != 200:
                    raise RuntimeError(f"Real enrollment failed for {user_id}: {response.status_code} {response.text}")
                payload = response.json()
                if payload["reference_count"] != 4 or payload["mean_template_status"] != "READY":
                    raise AssertionError(f"Unexpected gallery response: {payload}")
                return payload

            def verify(user_id: str, trial: dict[str, str], filename_suffix: str = "") -> dict[str, Any]:
                query_path = samples[trial["query_sample_id"]]
                response = client.post("/api/fingerprint/deepprint/verify", data={"user_id": user_id},
                    files={"file": (query_path.name + filename_suffix, query_path.read_bytes(), "image/tiff")})
                if response.status_code != 200:
                    raise RuntimeError(f"Real verification failed for {user_id}: {response.status_code} {response.text}")
                result = response.json()
                expected = "ACCEPTED" if result["score"] >= model_metadata["threshold"] else "REJECTED"
                if result["decision"] != expected or result["threshold"] != model_metadata["threshold"]:
                    raise AssertionError("API decision does not match the fixed SVM threshold.")
                saved_expected = "ACCEPTED" if trial["accepted"] == "1" else "REJECTED"
                if result["decision"] != saved_expected or not np.isclose(result["score"], float(trial["score"]), atol=1e-5, rtol=0):
                    raise AssertionError("Real API score/decision differs from the saved held-out test trial.")
                if result["pair_dimension"] != 1025 or result["reference_count"] != 4:
                    raise AssertionError(f"API contract mismatch: {result}")
                return result

            def gallery_state(user_id: str) -> tuple[str, str, np.ndarray]:
                with connect() as db:
                    row = db.execute("SELECT private_path,reference_count,threshold FROM deepprint_fingerprint_galleries WHERE user_id=?", (user_id,)).fetchone()
                if row is None:
                    raise AssertionError(f"No gallery row for {user_id}")
                path = (root / row["private_path"]).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise AssertionError("Gallery path escaped private storage.")
                with np.load(path, allow_pickle=False) as archive:
                    references = np.asarray(archive["reference_embeddings"])
                    template = np.asarray(archive["mean_template"])
                    metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
                if row["reference_count"] != 4 or references.shape != (4, 512) or template.shape != (512,):
                    raise AssertionError("Stored gallery dimensions/reference count are invalid.")
                if not np.isfinite(references).all() or not np.isfinite(template).all():
                    raise AssertionError("Stored gallery contains non-finite features.")
                if metadata.get("user_id") != user_id:
                    raise AssertionError("Gallery metadata owner mismatch.")
                return str(path), sha256(path), template

            # A: same fingerprint, four references and an unused fifth impression.
            enroll("campaign_genuine", genuine)
            query_path = samples[genuine["query_sample_id"]]
            genuine_path, genuine_hash, template = gallery_state("campaign_genuine")
            genuine_result = verify("campaign_genuine", genuine)
            gallery_bytes = Path(genuine_path).read_bytes()
            raw_images_absent = query_path.read_bytes() not in gallery_bytes and all(
                samples[sample_id].read_bytes() not in gallery_bytes
                for sample_id in genuine["reference_sample_ids"].split("|")
            )

            # B: different finger of the same person; C: different person.
            enroll("campaign_same_person", same_person_different_finger)
            same_person_result = verify("campaign_same_person", same_person_different_finger)
            enroll("campaign_different_person", different_person)
            different_person_result = verify("campaign_different_person", different_person)

            # D: malformed images must fail safely and leave the valid gallery intact.
            invalid_gallery_before = gallery_state("campaign_genuine")[:2]
            invalid_cases: dict[str, bytes] = {
                "empty": b"",
                "corrupted": b"not-an-image-content",
                "unsupported_format": b"plain text is not an image",
                "invalid_tiff": b"II*\x00truncated-tiff",
                "tiny_image": png(np.full((32, 32), 180, dtype=np.uint8)),
                "invalid_dimensions": png(np.full((160, 40), 180, dtype=np.uint8)),
            }
            invalid_results = {}
            for case, content in invalid_cases.items():
                response = client.post("/api/fingerprint/deepprint/verify",
                    data={"user_id": "campaign_genuine"}, files={"file": (case + ".tif", content, "image/tiff")})
                invalid_results[case] = {"status_code": response.status_code,
                                         "code": response.json().get("detail", {}).get("code") if isinstance(response.json().get("detail"), dict) else None,
                                         "not_accepted": response.status_code != 200 or response.json().get("decision") != "ACCEPTED"}
                if not invalid_results[case]["not_accepted"]:
                    raise AssertionError(f"Invalid image was accepted: {case}")
            source_gray = cv2.imdecode(np.frombuffer(query_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            rgb = cv2.cvtColor(source_gray, cv2.COLOR_GRAY2RGB)
            rgb_bytes = png(rgb)
            rgb_response = client.post("/api/fingerprint/deepprint/verify",
                data={"user_id": "campaign_genuine"}, files={"file": ("rgb.png", rgb_bytes, "image/png")})
            rgb_result = {"status_code": rgb_response.status_code,
                          "decision": rgb_response.json().get("decision") if rgb_response.status_code == 200 else None,
                          "score": rgb_response.json().get("score") if rgb_response.status_code == 200 else None,
                          "note": "A real grayscale fingerprint re-encoded as RGB PNG is accepted by the grayscale decoder."}
            invalid_gallery_after = gallery_state("campaign_genuine")[:2]
            if invalid_gallery_before != invalid_gallery_after:
                raise AssertionError("Invalid verification changed the enrolled gallery.")

            # E: failed replacement (validation and injected file-write failure)
            # preserves bytes and DB pointer; a later successful replacement swaps
            # the pointer and deletes the obsolete feature file.
            replacement_ids = [
                row["sample_id"] for row in sample_rows
                if row["fingerprint_identity"] == "013::3" and row["extraction_status"] == "success"
            ]
            replacement_ids = sorted(replacement_ids, key=lambda sid: int(sample_metadata[sid]["impression_id"]))
            if len(replacement_ids) != 8:
                raise RuntimeError("Expected eight documented impressions for the controlled replacement fixture.")
            replacement_trial = {"reference_sample_ids": "|".join(replacement_ids[:4]), "query_sample_id": replacement_ids[4]}
            enroll("campaign_replace", replacement_trial)
            old_path, old_hash, old_template = gallery_state("campaign_replace")
            old_row = None
            with connect() as db:
                old_row = db.execute("SELECT private_path,enrolled_at FROM deepprint_fingerprint_galleries WHERE user_id='campaign_replace'").fetchone()
            bad_refs = replacement_ids[:3] + [replacement_ids[4]]
            bad_refs[-1] = replacement_ids[0]  # duplicate content is rejected before a write.
            bad_response = client.post("/api/fingerprint/deepprint/enrollment",
                data={"user_id": "campaign_replace", "consent": "true", "replace_existing": "true"},
                files={f"reference_{i+1}": (samples[sid].name, samples[sid].read_bytes(), "image/tiff")
                       for i, sid in enumerate(bad_refs)})
            validation_preserved = bad_response.status_code == 422
            if gallery_state("campaign_replace")[:2] != (old_path, old_hash):
                raise AssertionError("Validation failure changed the existing gallery.")

            original_save = route._save_gallery
            def fail_storage(*_args, **_kwargs):
                raise OSError("controlled test failure")
            route._save_gallery = fail_storage
            try:
                injected = client.post("/api/fingerprint/deepprint/enrollment",
                    data={"user_id": "campaign_replace", "consent": "true", "replace_existing": "true"},
                    files={f"reference_{i+1}": (samples[sid].name, samples[sid].read_bytes(), "image/tiff")
                           for i, sid in enumerate(replacement_ids[4:8])})
            finally:
                route._save_gallery = original_save
            injection_preserved = injected.status_code == 500 and gallery_state("campaign_replace")[:2] == (old_path, old_hash)
            no_partial_files = not list(root.rglob("*.npz.tmp"))
            if not injection_preserved or not no_partial_files:
                raise AssertionError("Injected storage failure did not preserve the old gallery.")

            success = client.post("/api/fingerprint/deepprint/enrollment",
                data={"user_id": "campaign_replace", "consent": "true", "replace_existing": "true"},
                files={f"reference_{i+1}": (samples[sid].name, samples[sid].read_bytes(), "image/tiff")
                       for i, sid in enumerate(replacement_ids[4:8])})
            if success.status_code != 200:
                raise RuntimeError(f"Successful replacement failed: {success.status_code} {success.text}")
            new_path, new_hash, new_template = gallery_state("campaign_replace")
            successful_swap = new_path != old_path and new_hash != old_hash and not Path(old_path).exists()
            if not successful_swap or np.array_equal(new_template, old_template):
                raise AssertionError("Successful replacement did not atomically swap to the new template.")

            # F: IDs are intentionally demo selectors, not authentication. Unknown
            # participants are rejected; selected IDs are still not an auth token.
            missing_person = client.get("/api/fingerprint/deepprint/enrollment", params={"user_id": "no_such_user"})
            participant_security = {
                "demo_mode": True,
                "browser_supplied_participant_id_is_authentication": False,
                "unknown_participant_status": missing_person.status_code,
                "secure_actor_to_user_binding": "BLOCKED: no authenticated actor/session exists in this Demo Mode API",
                "cross_user_isolation": "gallery lookup and feature-file owner metadata are scoped by selected user_id; this does not prevent a caller from selecting another known ID",
            }

            # Persist real, compact evidence only inside the temporary directory;
            # emitted JSON omits filenames and biometric vectors.
            report = {
                "status": status.json(),
                "threshold_unchanged": model_metadata["threshold"],
                "dataset_counts": {"subjects_total": 7, "finger_identities_total": 65,
                                   "samples_total": 520, "test_subjects": 2,
                                   "test_finger_identities": 20,
                                   "test_genuine_trials": 80, "test_impostor_trials": 400},
                "scenarios": {
                    "A_same_finger": {"actual_subject": sample_metadata[genuine["query_sample_id"]]["subject_id"],
                        "finger_identity": genuine["claimed_fingerprint_identity"], "references": 4, "probe": 1,
                        "score": genuine_result["score"], "threshold": genuine_result["threshold"],
                        "decision": genuine_result["decision"], "ground_truth": "genuine",
                        "false_rejection": genuine_result["decision"] == "REJECTED",
                        "gallery_template_sha256": hashlib.sha256(template.tobytes()).hexdigest(),
                        "no_raw_reference_bytes_in_gallery": raw_images_absent},
                    "B_different_finger_same_person": {"actual_subject": same_person_different_finger["actual_subject_id"],
                        "actual_finger": same_person_different_finger["actual_fingerprint_identity"],
                        "claimed_finger": same_person_different_finger["claimed_fingerprint_identity"],
                        "references": 4, "probe": 1, "score": same_person_result["score"],
                        "threshold": same_person_result["threshold"], "decision": same_person_result["decision"],
                        "false_acceptance": same_person_result["decision"] == "ACCEPTED"},
                    "C_different_person": {"actual_subject": different_person["actual_subject_id"],
                        "claimed_subject": different_person["claimed_subject_id"],
                        "actual_finger": different_person["actual_fingerprint_identity"],
                        "claimed_finger": different_person["claimed_fingerprint_identity"],
                        "references": 4, "probe": 1, "score": different_person_result["score"],
                        "threshold": different_person_result["threshold"], "decision": different_person_result["decision"],
                        "false_acceptance": different_person_result["decision"] == "ACCEPTED"},
                    "D_invalid_images": {"cases": invalid_results, "rgb_input": rgb_result,
                        "gallery_unchanged": invalid_gallery_before == invalid_gallery_after},
                    "E_replacement": {"validation_failure_preserved_old_gallery": validation_preserved,
                        "controlled_storage_failure_preserved_old_gallery": injection_preserved,
                        "no_partial_temp_files": no_partial_files,
                        "successful_replacement_swapped_gallery": successful_swap,
                        "versioning": "unique private file path; no numeric version field"},
                    "F_participant_security": participant_security,
                },
                "temporary_storage_cleaned": True,
                "real_encoder_and_svm": True,
                "model_artifact_hashes": {"checkpoint_sha256": model_metadata["checkpoint_sha256"],
                                          "svm_sha256": model_metadata["svm_sha256"]},
            }
    report["temporary_storage_cleaned"] = not Path(temporary).exists()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

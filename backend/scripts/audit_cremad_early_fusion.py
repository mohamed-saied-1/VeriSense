"""Audit and extract the approved paired CREMA-D videos and WAVs for fusion.

The video stage reuses VeriSense's ``improved_v2`` face extractor. The audio
stage delegates to the frozen packaged ECAPA runtime in ``.venv-ecapa``. Outputs
are research-only and created in a new run directory; existing outputs are never
overwritten. No production database or gallery is opened.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
PREPARATION = ROOT / "data" / "experiments" / "early_fusion_cremad_preparation"
DEFAULT_REPO = ROOT / "data" / "external" / "CREMA-D"
DEFAULT_PLAN = PREPARATION / "download_plan_1gb.json"
DEFAULT_SPLIT = PREPARATION / "split_manifest_1gb.json"
EXPECTED_PLAN_SHA256 = "54c4ac2d5c59bd6ed6c2f233c5be7b4abda5fc62885aba2f1568ad63aa8e24e6"
EXPECTED_SPLIT_SHA256 = "f01a2fa0a07b9e0d242696763772f5ec2eea6a21d1004fb5abe46b2c000749b6"
EXPECTED_INVENTORY_SHA256 = "9df6774a957112a16a964c0cbe07533145c833edd3058d15c0fdebbe6644f382"
EXPECTED_MEDIA_BYTES = 975_581_644
EXPECTED_PAIRS = 2_617
FACE_DIM = 8_110
VOICE_DIM = 192
LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"
ACTOR_RE = re.compile(r"^(\d{4})_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _is_pointer(path: Path) -> bool:
    with path.open("rb") as stream:
        return stream.read(128).startswith(LFS_PREFIX)


def _face_clip(path: Path) -> tuple[np.ndarray, dict]:
    from app.features import face_features

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("video_open_failed")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise ValueError("video_has_no_decodable_frames")
        indices = sorted(set(np.linspace(0, frame_count - 1, num=min(5, frame_count), dtype=int).tolist()))
        descriptors: list[np.ndarray] = []
        frame_records = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok or frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                frame_records.append({"frame_index": int(index), "status": "rejected", "reason": "frame_decode_failed"})
                continue
            encoded_ok, encoded = cv2.imencode(".jpg", frame)
            if not encoded_ok:
                frame_records.append({"frame_index": int(index), "status": "rejected", "reason": "frame_encode_failed"})
                continue
            try:
                feature, quality = face_features(encoded.tobytes())
                feature = np.asarray(feature, dtype=np.float32).reshape(-1)
                if feature.shape != (FACE_DIM,) or not np.isfinite(feature).all():
                    raise ValueError("invalid_face_descriptor_dimension_or_values")
                descriptors.append(feature)
                frame_records.append({"frame_index": int(index), "status": "usable",
                                      "quality": quality})
            except Exception as exc:
                frame_records.append({"frame_index": int(index), "status": "rejected",
                                      "reason": f"{type(exc).__name__}:{str(exc)[:200]}"})
        if not descriptors:
            raise ValueError("no_sampled_frame_produced_valid_face_descriptor")
        clip = np.mean(np.stack(descriptors), axis=0, dtype=np.float64).astype(np.float32)
        if clip.shape != (FACE_DIM,) or not np.isfinite(clip).all():
            raise ValueError("invalid_aggregated_face_descriptor")
        return clip, {"frame_count": frame_count, "sampled_frame_count": len(indices),
                      "valid_face_frame_count": len(descriptors), "frames": frame_records,
                      "aggregation": "arithmetic_mean_of_valid_sampled_improved_v2_frame_descriptors"}
    finally:
        capture.release()


def _audio_container_check(path: Path) -> dict:
    import soundfile as sf
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.ndim != 2 or audio.shape[0] == 0 or audio.shape[1] == 0:
        raise ValueError("audio_empty_or_invalid_dimensions")
    if not np.isfinite(audio).all():
        raise ValueError("audio_contains_non_finite_values")
    if sample_rate <= 0:
        raise ValueError("audio_invalid_sample_rate")
    return {"sample_rate": int(sample_rate), "channels": int(audio.shape[1]),
            "duration_seconds": float(audio.shape[0] / sample_rate),
            "finite_samples": True}


def _paired_files(repo: Path, selected: set[str], assignments: dict[str, str], inventory_path: Path) -> list[dict]:
    if sha256(inventory_path) != EXPECTED_INVENTORY_SHA256:
        raise ValueError("CREMA-D pointer inventory checksum does not match the approved inventory")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    records = {row["relative_path"]: row for row in inventory["media_file_inventory"]
               if row.get("actor_id") in selected}
    found: dict[str, dict[str, Path]] = {"video": {}, "audio": {}}
    for modality, folder, suffix in (("video", "VideoFlash", ".flv"), ("audio", "AudioWAV", ".wav")):
        directory = repo / folder
        if not directory.is_dir():
            raise ValueError(f"Required CREMA-D directory missing: {directory}")
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() != suffix:
                continue
            actor_match = ACTOR_RE.match(path.stem)
            if actor_match is None:
                raise ValueError(f"Unexpected CREMA-D media filename: {path.name}")
            actor = actor_match.group(1)
            if actor not in selected:
                continue
            if path.stem in found[modality]:
                raise ValueError(f"Duplicate exact CREMA-D stem for {modality}: {path.stem}")
            if _is_pointer(path):
                raise ValueError(f"Selected media remains an unresolved LFS pointer: {path}")
            found[modality][path.stem] = path
            record = records.get(path.relative_to(repo).as_posix())
            if record is None:
                raise ValueError(f"Selected media path is not in the approved inventory: {path}")
            expected_size = int(record["expected_or_actual_size_bytes"])
            expected_hash = str(record["lfs_object_sha256"])
            if path.stat().st_size != expected_size or sha256(path) != expected_hash:
                raise ValueError(f"Materialized media differs from its approved LFS object: {path}")
            found[modality][path.stem] = path
    if found["video"].keys() != found["audio"].keys():
        raise ValueError("Selected VideoFlash and AudioWAV stems do not match exactly")
    if len(found["video"]) != EXPECTED_PAIRS:
        raise ValueError(f"Expected {EXPECTED_PAIRS} materialized pairs, found {len(found['video'])}")
    rows = [{"stem": stem, "actor_id": stem[:4], "split": assignments[stem[:4]],
             "video_path": found["video"][stem], "audio_path": found["audio"][stem]}
            for stem in sorted(found["video"])]
    expected_paths = {row.get("relative_path") for row in inventory["media_file_inventory"]
                      if row.get("actor_id") in selected and row.get("media_kind") in {"video", "audio"}}
    actual_paths = {p.relative_to(repo).as_posix() for group in found.values() for p in group.values()}
    if actual_paths != expected_paths:
        raise ValueError("Materialized selected media path set differs from the approved inventory")
    if sum(row["video_path"].stat().st_size + row["audio_path"].stat().st_size for row in rows) != EXPECTED_MEDIA_BYTES:
        raise ValueError("Materialized selected media byte total differs from the approved 1 GB plan")
    return rows


def run_audit(repo: Path, plan_path: Path, split_path: Path, out_root: Path,
              ecapa_python: Path, run_id: str | None = None) -> dict:
    if sha256(plan_path) != EXPECTED_PLAN_SHA256 or sha256(split_path) != EXPECTED_SPLIT_SHA256:
        raise ValueError("Approved CREMA-D plan or split hash does not match the recorded immutable input")
    plan, split = json.loads(plan_path.read_text()), json.loads(split_path.read_text())
    selected = plan["selected_actor_ids"]
    assignments = split["assignments"]
    grouped = plan["actor_ids_by_split"]
    if (len(selected) != 32 or len(set(selected)) != 32 or split.get("subset_actor_ids") != selected
            or split.get("subset_actor_ids_by_split") != grouped
            or split.get("subset_identity_counts") != {"train": 22, "validation": 5, "test": 5}
            or any(assignments.get(actor) != name for name, ids in grouped.items() for actor in ids)
            or plan.get("total_bytes") != EXPECTED_MEDIA_BYTES):
        raise ValueError("Approved CREMA-D identities, split counts, or media totals are inconsistent")
    if not ecapa_python.is_file():
        raise FileNotFoundError(f"Dedicated ECAPA interpreter not found: {ecapa_python}")
    rid = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ")
    quality_dir, feature_dir = out_root / "quality" / rid, out_root / "features" / rid
    quality_dir.mkdir(parents=True, exist_ok=False)
    feature_dir.mkdir(parents=True, exist_ok=False)
    pairs = _paired_files(repo, set(selected), assignments, PREPARATION / "inventory.json")
    face_rows: dict[str, np.ndarray] = {}
    audit_rows: list[dict] = []
    voice_manifest_rows: list[dict] = []
    for index, pair in enumerate(pairs, 1):
        row = {"stem": pair["stem"], "actor_id": pair["actor_id"], "split": pair["split"],
               "video_path": pair["video_path"].relative_to(repo).as_posix(),
               "audio_path": pair["audio_path"].relative_to(repo).as_posix(),
               "video_sha256": None, "audio_sha256": None, "face_status": "rejected",
               "face_reason": None, "audio_status": "rejected", "audio_reason": None,
               "ecapa_status": "pending", "ecapa_reason": None, "usable_pair": False}
        try:
            row["video_sha256"] = sha256(pair["video_path"])
            descriptor, details = _face_clip(pair["video_path"])
            face_rows[pair["stem"]] = descriptor
            row.update(face_status="success", face_dimension=int(descriptor.size), face_quality=details)
        except Exception as exc:
            row["face_reason"] = f"{type(exc).__name__}:{str(exc)[:240]}"
        try:
            row["audio_sha256"] = sha256(pair["audio_path"])
            row["audio_quality"] = _audio_container_check(pair["audio_path"])
            row["audio_status"] = "container_valid"
            voice_manifest_rows.append({"stem": pair["stem"], "path": str(pair["audio_path"].resolve()),
                                       "sha256": row["audio_sha256"]})
        except Exception as exc:
            row["audio_reason"] = f"{type(exc).__name__}:{str(exc)[:240]}"
        audit_rows.append(row)
        if index % 100 == 0:
            print(f"Audited video/audio containers: {index}/{len(pairs)}", flush=True)

    manifest_path = feature_dir / "ecapa_input_manifest.json"
    manifest_path.write_text(json.dumps(voice_manifest_rows, indent=2), encoding="utf-8")
    voice_npz, voice_meta = feature_dir / "ecapa_embeddings.npz", feature_dir / "ecapa_metadata.json"
    worker = ROOT / "backend" / "scripts" / "extract_cremad_ecapa_batch.py"
    runtime_cache = feature_dir / ".runtime_cache"
    subprocess.run([str(ecapa_python), str(worker), "--manifest", str(manifest_path),
                    "--output", str(voice_npz), "--metadata", str(voice_meta),
                    "--runtime-cache", str(runtime_cache)], cwd=ROOT, check=True)
    manifest_path.unlink(missing_ok=True)
    ecapa_meta = json.loads(voice_meta.read_text(encoding="utf-8"))
    with np.load(voice_npz, allow_pickle=False) as cache:
        voice_stems = cache["stems"].astype(str)
        voice_vectors = cache["embeddings"].astype(np.float32)
    if voice_vectors.shape != (len(voice_stems), VOICE_DIM) or not np.isfinite(voice_vectors).all():
        raise ValueError("ECAPA output cache has invalid shape or non-finite values")
    voice_map = {stem: voice_vectors[i] for i, stem in enumerate(voice_stems)}
    voice_status = {row["stem"]: row for row in ecapa_meta["successes"]}
    failures = {row["stem"]: row["reason"] for row in ecapa_meta["failures"]}
    for row in audit_rows:
        status = voice_status.get(row["stem"])
        if status is not None:
            row["ecapa_status"] = "success"
            row["ecapa_dimension"] = VOICE_DIM
            row["ecapa_quality"] = status["quality"]
        else:
            row["ecapa_status"] = "rejected"
            row["ecapa_reason"] = failures.get(row["stem"], "no_ecapa_result")
        row["usable_pair"] = row["face_status"] == "success" and row["ecapa_status"] == "success"

    usable = [row for row in audit_rows if row["usable_pair"]]
    stems = np.asarray([row["stem"] for row in usable], dtype=str)
    actors = np.asarray([row["actor_id"] for row in usable], dtype=str)
    splits = np.asarray([row["split"] for row in usable], dtype=str)
    face_matrix = np.stack([face_rows[row["stem"]] for row in usable]).astype(np.float32) if usable else np.empty((0, FACE_DIM), np.float32)
    voice_matrix = np.stack([voice_map[row["stem"]] for row in usable]).astype(np.float32) if usable else np.empty((0, VOICE_DIM), np.float32)
    cache_path = feature_dir / "paired_features.npz"
    with tempfile.NamedTemporaryFile(dir=feature_dir, prefix="paired-", suffix=".npz", delete=False) as stream:
        temp_cache = Path(stream.name)
    try:
        np.savez_compressed(temp_cache, stems=stems, actor_ids=actors, splits=splits,
                            face_features=face_matrix, voice_embeddings=voice_matrix)
        os.replace(temp_cache, cache_path)
    finally:
        temp_cache.unlink(missing_ok=True)

    count_by_split = {name: sum(row["usable_pair"] and row["split"] == name for row in audit_rows)
                      for name in ("train", "validation", "test")}
    eligible_by_split = {name: sorted({row["actor_id"] for row in audit_rows
                                       if row["usable_pair"] and row["split"] == name})
                         for name in count_by_split}
    split_ready = {name: [actor for actor in grouped[name]
                          if sum(r["usable_pair"] and r["actor_id"] == actor for r in audit_rows) >= 5]
                   for name in grouped}
    minimums = {"train": 15, "validation": 4, "test": 4}
    ready = all(len(split_ready[name]) >= minimums[name] for name in minimums)
    audit = {
        "status": "QUALITY_AUDIT_COMPLETE_READY_FOR_TRAINING" if ready else "QUALITY_AUDIT_COMPLETE_TRAINING_BLOCKED",
        "created_utc": datetime.now(timezone.utc).isoformat(), "run_id": rid,
        "plan_sha256": sha256(plan_path), "split_sha256": sha256(split_path),
        "dataset_repo": str(repo.resolve()), "selected_actor_ids": selected,
        "identity_counts_original": {"train": 22, "validation": 5, "test": 5},
        "identity_counts_with_at_least_five_usable_pairs": {k: len(v) for k, v in split_ready.items()},
        "eligible_actor_ids": split_ready, "minimum_identity_requirements": minimums,
        "minimum_identity_requirements_satisfied": ready,
        "selected_pair_count": len(pairs), "face_success_count": len(face_rows),
        "face_failure_count": len(pairs) - len(face_rows),
        "ecapa_input_count": len(voice_manifest_rows), "ecapa_success_count": len(voice_map),
        "ecapa_failure_count": len(voice_manifest_rows) - len(voice_map),
        "audio_container_failure_count": len(pairs) - len(voice_manifest_rows),
        "usable_paired_sample_count": len(usable), "usable_pair_count_by_split": count_by_split,
        "usable_actor_ids_by_split": eligible_by_split,
        "feature_dimensions": {"face_improved_v2": FACE_DIM, "ecapa_tdnn": VOICE_DIM},
        "face_extractor": "app.features.face_features/improved_v2",
        "face_aggregation": "arithmetic mean of valid sampled-frame descriptors",
        "video_frames_sampled_per_clip": 5, "opencv_version": cv2.__version__,
        "ecapa_model_version": ecapa_meta["model_version"],
        "ecapa_encoder_sha256": ecapa_meta["encoder_sha256"],
        "ecapa_feature_config_id": ecapa_meta["feature_config_id"],
        "ecapa_package_file_sha256": ecapa_meta["package_file_sha256"],
        "source_media_hashes_recorded": True,
        "raw_media_copied_to_output": False,
        "paired_feature_cache": str(cache_path.resolve()),
        "face_feature_cache_shape": list(face_matrix.shape),
        "voice_embedding_cache_shape": list(voice_matrix.shape),
    }
    write_json_atomic(quality_dir / "audit.json", audit)
    with (quality_dir / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["stem", "actor_id", "split", "video_path", "audio_path", "video_sha256", "audio_sha256",
                  "face_status", "face_reason", "audio_status", "audio_reason", "ecapa_status", "ecapa_reason", "usable_pair"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in audit_rows)
    write_json_atomic(feature_dir / "feature_metadata.json", {
        "run_id": rid, "cache_sha256": sha256(cache_path), "sample_manifest_sha256": sha256(quality_dir / "samples.csv"),
        "paired_features_sha256": sha256(cache_path), "plan_sha256": sha256(plan_path), "split_sha256": sha256(split_path),
        "face_extractor_source_sha256": sha256(ROOT / "backend" / "app" / "features.py"),
        "ecapa_package_manifest_sha256": sha256(ROOT / "backend" / "ml_artifacts" / "VeriSense_ECAPA_Speaker_Verification" / "VeriSense_ECAPA_Speaker_Verification" / "checksums.sha256"),
        "ecapa_encoder_sha256": ecapa_meta["encoder_sha256"], "dimensions": [FACE_DIM, VOICE_DIM],
    })
    print(json.dumps({k: audit[k] for k in ("status", "usable_paired_sample_count", "face_success_count",
                                            "face_failure_count", "ecapa_success_count", "ecapa_failure_count",
                                            "identity_counts_with_at_least_five_usable_pairs", "minimum_identity_requirements_satisfied",
                                            "paired_feature_cache")}, indent=2))
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "experiments" / "early_fusion_cremad")
    parser.add_argument("--ecapa-python", type=Path, default=ROOT / ".venv-ecapa" / "Scripts" / "python.exe")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    try:
        run_audit(args.repo.resolve(), args.plan.resolve(), args.split.resolve(), args.out.resolve(),
                  args.ecapa_python.resolve(), args.run_id)
    except Exception as exc:
        print(json.dumps({"status": "AUDIT_FAILED", "reason": f"{type(exc).__name__}: {exc}"}, indent=2), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

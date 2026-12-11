import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_cremad_pairing.py"
spec = importlib.util.spec_from_file_location("cremad_plan_download", SCRIPT)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)


def _write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_pointer(path: Path, payload: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    oid = hashlib.sha256(payload).hexdigest()
    path.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{oid}\nsize {len(payload)}\n", encoding="ascii"
    )
    return {"sha256": oid, "size_bytes": len(payload)}


def _approved_fixture(tmp_path: Path, monkeypatch):
    repo = tmp_path / "CREMA-D"
    actor_ids = ["1001", "1002", "1003"]
    grouped = {"train": ["1001"], "validation": ["1002"], "test": ["1003"]}
    assignments = {"1001": "train", "1002": "validation", "1003": "test", "1004": "train"}
    payloads = {}
    file_records = []
    actor_rows = []
    video_total = audio_total = 0
    for actor in actor_ids:
        actor_video = actor_audio = 0
        for idx in range(5):
            stem = f"{actor}_IEO_HAP_{idx:02d}"
            video_payload = f"video:{stem}".encode()
            audio_payload = f"audio:{stem}".encode()
            for folder, suffix, kind, payload in (
                ("VideoFlash", ".flv", "video", video_payload),
                ("AudioWAV", ".wav", "audio", audio_payload),
            ):
                path = repo / folder / f"{stem}{suffix}"
                pointer = _write_pointer(path, payload)
                rel = path.relative_to(repo).as_posix()
                payloads[rel] = payload
                file_records.append({"actor_id": actor, "relative_path": rel, "media_kind": kind,
                    "is_lfs_pointer": True, "lfs_object_sha256": pointer["sha256"],
                    "expected_or_actual_size_bytes": pointer["size_bytes"]})
                if kind == "video": actor_video += pointer["size_bytes"]
                else: actor_audio += pointer["size_bytes"]
        video_total += actor_video
        audio_total += actor_audio
        actor_rows.append({"actor_id": actor, "split": assignments[actor], "matched_sample_count": 5,
            "video_bytes": actor_video, "audio_bytes": actor_audio,
            "total_bytes": actor_video + actor_audio})
    # An unselected actor exists in the local repository/inventory and must not
    # enter the selected transfer manifest or include filters.
    stem = "1004_IEO_HAP_00"
    for folder, suffix, kind, payload in (
        ("VideoFlash", ".flv", "video", b"unselected-video"),
        ("AudioWAV", ".wav", "audio", b"unselected-audio"),
    ):
        path = repo / folder / f"{stem}{suffix}"
        pointer = _write_pointer(path, payload)
        file_records.append({"actor_id": "1004", "relative_path": path.relative_to(repo).as_posix(),
            "media_kind": kind, "is_lfs_pointer": True, "lfs_object_sha256": pointer["sha256"],
            "expected_or_actual_size_bytes": pointer["size_bytes"]})
        payloads[path.relative_to(repo).as_posix()] = payload
    total = video_total + audio_total
    budget = total + 100
    mod.APPROVED_BYTE_CAP = budget
    mod.APPROVED_ACTOR_COUNT = 3
    mod.APPROVED_PAIR_COUNT = 15
    mod.APPROVED_VIDEO_BYTES = video_total
    mod.APPROVED_AUDIO_BYTES = audio_total
    mod.APPROVED_TOTAL_BYTES = total
    mod.APPROVED_SPLIT_COUNTS = {"train": 1, "validation": 1, "test": 1}

    plan = {"status": "PLAN_AVAILABLE", "max_budget_bytes": budget,
        "selected_actor_count": 3, "selected_paired_sample_count": 15,
        "video_bytes": video_total, "audio_bytes": audio_total, "total_bytes": total,
        "remaining_budget_bytes": budget - total,
        "train_validation_test_actor_counts": mod.APPROVED_SPLIT_COUNTS,
        "constraints_satisfied": True, "budget_satisfied": True,
        "selected_actor_ids_unique": True, "selected_actors_all_eligible": True,
        "selected_splits_disjoint": True, "preserved_original_split_assignments": True,
        "media_downloaded": False, "selected_actor_ids": actor_ids,
        "actor_ids_by_split": grouped, "per_actor_cost_breakdown": actor_rows}
    split = {"status": "PLAN_AVAILABLE", "seed": mod.SEED, "assignments": assignments,
        "eligible_actor_ids": actor_ids,
        "subset_actor_ids": actor_ids, "subset_actor_ids_by_split": grouped,
        "subset_identity_counts": mod.APPROVED_SPLIT_COUNTS,
        "assignments_preserved_exactly": True, "media_downloaded": False}
    inventory = {"status": "AUDIT_COMPLETE_METADATA_ONLY", "media_file_inventory": file_records}

    plan_path = tmp_path / "approved_plan.json"
    split_path = tmp_path / "approved_split.json"
    original_split_path = tmp_path / "original_split.json"
    inventory_path = tmp_path / "inventory.json"
    _write_json(plan_path, plan)
    _write_json(split_path, split)
    _write_json(original_split_path, {"seed": mod.SEED, "assignments": assignments})
    _write_json(inventory_path, inventory)
    mod.APPROVED_PLAN_SHA256 = mod._sha256(plan_path)
    mod.APPROVED_SPLIT_SHA256 = mod._sha256(split_path)
    mod.ORIGINAL_SPLIT_SHA256 = mod._sha256(original_split_path)
    mod.APPROVED_INVENTORY_SHA256 = mod._sha256(inventory_path)

    git_dir = repo / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    commit = "a" * 40
    mod.APPROVED_COMMIT = commit
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="ascii")
    (git_dir / "refs" / "heads" / "main").write_text(commit + "\n", encoding="ascii")
    (git_dir / "config").write_text(
        '[remote "origin"]\n\turl = https://github.com/CheyneyComputerScience/CREMA-D.git\n', encoding="utf-8"
    )
    return {"repo": repo, "plan_path": plan_path, "split_path": split_path,
        "original_split_path": original_split_path, "inventory_path": inventory_path,
        "plan": plan, "split": split, "assignments": assignments,
        "payloads": payloads, "video_bytes": video_total, "audio_bytes": audio_total,
        "total_bytes": total, "commit": commit}


def test_exact_approved_plan_and_split_contract_validate(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    plan, split, ids = mod.validate_approved_plan_files(fx["plan_path"], fx["split_path"], fx["original_split_path"])
    assert ids == ["1001", "1002", "1003"]
    assert split["assignments"] == fx["assignments"]
    assert plan["total_bytes"] == fx["total_bytes"]


def test_plan_split_mismatch_is_rejected(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    changed = json.loads(fx["split_path"].read_text())
    changed["subset_actor_ids_by_split"]["test"] = ["1004"]
    _write_json(fx["split_path"], changed)
    mod.APPROVED_SPLIT_SHA256 = mod._sha256(fx["split_path"])
    with pytest.raises(ValueError, match="split groups/counts differ"):
        mod.validate_approved_plan_files(fx["plan_path"], fx["split_path"], fx["original_split_path"])


def test_approved_inventory_duplicate_paths_are_rejected(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    inventory = json.loads(fx["inventory_path"].read_text())
    inventory["media_file_inventory"].append(inventory["media_file_inventory"][0])
    _write_json(fx["inventory_path"], inventory)
    mod.APPROVED_INVENTORY_SHA256 = mod._sha256(fx["inventory_path"])
    with pytest.raises(ValueError, match="duplicate media path"):
        mod.validate_selected_pointer_files(fx["repo"], fx["plan"], fx["inventory_path"])


def test_download_refuses_a_different_checked_out_commit(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    mod.APPROVED_COMMIT = "b" * 40
    monkeypatch.setattr(mod.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="differs from the approved inventory commit"):
        mod._git_repo_info(fx["repo"])


def test_changed_approved_plan_hash_is_rejected(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    plan = json.loads(fx["plan_path"].read_text())
    plan["selected_actor_ids"][0] = "1004"
    _write_json(fx["plan_path"], plan)
    with pytest.raises(ValueError, match="plan SHA-256 changed"):
        mod.validate_approved_plan_files(fx["plan_path"], fx["split_path"], fx["original_split_path"])


def test_selected_pointer_paths_and_exact_byte_totals(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    pointer_set = mod.validate_selected_pointer_files(fx["repo"], fx["plan"], fx["inventory_path"])
    assert pointer_set["paired_sample_count"] == 15
    assert pointer_set["video_bytes"] == fx["video_bytes"]
    assert pointer_set["audio_bytes"] == fx["audio_bytes"]
    assert pointer_set["total_bytes"] == fx["total_bytes"]
    assert all(item["actor_id"] != "1004" for item in pointer_set["video_files"].values())
    patterns = mod._selected_patterns(["1001", "1002", "1003"])
    assert len(patterns) == 6
    assert all("AudioMP3" not in pattern and pattern.startswith(("VideoFlash/", "AudioWAV/")) for pattern in patterns)


def test_pointer_missing_changed_and_corrupted_fail_closed(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    missing = fx["repo"] / "VideoFlash" / "1001_IEO_HAP_00.flv"
    missing.unlink()
    with pytest.raises(ValueError, match="missing"):
        mod.validate_selected_pointer_files(fx["repo"], fx["plan"], fx["inventory_path"])

    fx = _approved_fixture(tmp_path / "changed", monkeypatch)
    changed = fx["repo"] / "AudioWAV" / "1002_IEO_HAP_00.wav"
    _write_pointer(changed, b"different payload")
    with pytest.raises(ValueError, match="pointer changed"):
        mod.validate_selected_pointer_files(fx["repo"], fx["plan"], fx["inventory_path"])

    fx = _approved_fixture(tmp_path / "corrupt", monkeypatch)
    corrupt = fx["repo"] / "VideoFlash" / "1003_IEO_HAP_00.flv"
    corrupt.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:bad\n")
    with pytest.raises(ValueError, match="Malformed Git LFS pointer"):
        mod.validate_selected_pointer_files(fx["repo"], fx["plan"], fx["inventory_path"])


def test_exact_byte_cap_is_enforced(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    mod.APPROVED_BYTE_CAP = fx["total_bytes"] - 1
    with pytest.raises(ValueError, match="absolute 1,000,000,000-byte cap"):
        mod.validate_selected_pointer_files(fx["repo"], fx["plan"], fx["inventory_path"])


def test_dry_run_is_default_and_never_calls_transfer(tmp_path, monkeypatch, capsys):
    fx = _approved_fixture(tmp_path, monkeypatch)
    mod.ORIGINAL_SPLIT_PATH = fx["original_split_path"]
    monkeypatch.setattr(mod, "OUTPUT", tmp_path / "receipts")
    monkeypatch.setattr(mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("dry-run called a subprocess"))
    monkeypatch.setattr("sys.argv", [str(SCRIPT), "--repo", str(fx["repo"]),
        "--download-plan", str(fx["plan_path"]), "--split-manifest", str(fx["split_path"]),
        "--inventory", str(fx["inventory_path"])])
    assert mod.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "DRY_RUN_VALIDATED"
    assert output["no_git_lfs_transfer_performed"] is True
    assert output["execution_command"].endswith("--execute-download")
    assert output["materialize_command"].endswith("--execute-download --materialize")
    assert not (tmp_path / "receipts").exists()


def test_explicit_approval_is_required_to_execute(tmp_path, monkeypatch, capsys):
    fx = _approved_fixture(tmp_path, monkeypatch)
    mod.ORIGINAL_SPLIT_PATH = fx["original_split_path"]
    monkeypatch.setattr(mod, "OUTPUT", tmp_path / "receipts")
    monkeypatch.setattr(mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(mod, "execute_approved_download", lambda *a, **k: pytest.fail("executed without approval"))
    monkeypatch.setattr("sys.argv", [str(SCRIPT), "--repo", str(fx["repo"]),
        "--download-plan", str(fx["plan_path"]), "--split-manifest", str(fx["split_path"]),
        "--inventory", str(fx["inventory_path"])])
    assert mod.main() == 0
    assert json.loads(capsys.readouterr().out)["dry_run_default"] is True


def test_resume_uses_cached_objects_and_post_download_checksums(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    objects_dir = fx["repo"] / ".git" / "lfs" / "objects"
    pointer_set = mod.validate_selected_pointer_files(fx["repo"], fx["plan"], fx["inventory_path"])
    for oid, obj in pointer_set["objects"].items():
        payload = next(value for value in fx["payloads"].values() if hashlib.sha256(value).hexdigest() == oid)
        obj_path = mod._lfs_object_path(objects_dir, oid)
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        obj_path.write_bytes(payload)
    monkeypatch.setattr(mod.shutil, "which", lambda name: "git.exe" if name == "git" else "git-lfs.exe")
    receipt_dir = tmp_path / "receipts"
    monkeypatch.setattr(mod, "OUTPUT", receipt_dir)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[-3:] == ["rev-parse", "--verify", "HEAD"]:
            return SimpleNamespace(stdout=fx["commit"] + "\n")
        if command[-3:] == ["remote", "get-url", "origin"]:
            return SimpleNamespace(stdout=mod.APPROVED_ORIGIN + "\n")
        if command[-2:] == ["lfs", "version"]:
            return SimpleNamespace(stdout="git-lfs/3.6.1\n")
        if command[-2:] == ["lfs", "env"]:
            return SimpleNamespace(stdout=f"LocalMediaDir={objects_dir}\n")
        if "fetch" in command:
            include = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--include="))
            assert "AudioMP3" not in include
            assert "VideoFlash/1001_*.flv" in include
            assert "AudioWAV/1003_*.wav" in include
            assert "--all" not in command and "pull" not in command
            return SimpleNamespace(stdout="")
        if "checkout" in command:
            for rel in command[5:]:
                (fx["repo"] / rel).write_bytes(fx["payloads"][rel])
            return SimpleNamespace(stdout="")
        pytest.fail(f"unexpected subprocess command: {command}")

    receipt = mod.execute_approved_download(fx["repo"], fx["plan_path"], fx["split_path"],
        fx["inventory_path"], fx["original_split_path"], materialize=True, run=fake_run)
    assert receipt["verified_object_count"] == len(pointer_set["objects"])
    assert receipt["expected_network_media_payload_bytes_uncached_before_fetch"] == 0
    assert receipt["media_downloaded_by_this_run"] is False
    assert receipt["materialization_verified"] is True
    assert receipt["working_tree_media_payload_bytes_after"] == fx["total_bytes"]
    assert receipt["unselected_new_lfs_object_ids"] == []
    assert (receipt_dir / Path(receipt["receipt_path"]).name).is_file()
    assert any("fetch" in command for command in calls)
    assert any("checkout" in command for command in calls)


def test_corrupt_cached_object_fails_checksum_verification(tmp_path, monkeypatch):
    fx = _approved_fixture(tmp_path, monkeypatch)
    objects_dir = fx["repo"] / ".git" / "lfs" / "objects"
    pointer_set = mod.validate_selected_pointer_files(fx["repo"], fx["plan"], fx["inventory_path"])
    first_oid = next(iter(pointer_set["objects"]))
    for oid, obj in pointer_set["objects"].items():
        if oid == first_oid:
            continue
        payload = next(value for value in fx["payloads"].values() if hashlib.sha256(value).hexdigest() == oid)
        cache_path = mod._lfs_object_path(objects_dir, oid)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(payload)
    monkeypatch.setattr(mod.shutil, "which", lambda name: "git.exe")

    def fake_run(command, **kwargs):
        if command[-3:] == ["rev-parse", "--verify", "HEAD"]: return SimpleNamespace(stdout=fx["commit"] + "\n")
        if command[-3:] == ["remote", "get-url", "origin"]: return SimpleNamespace(stdout=mod.APPROVED_ORIGIN)
        if command[-2:] == ["lfs", "version"]: return SimpleNamespace(stdout="git-lfs")
        if command[-2:] == ["lfs", "env"]: return SimpleNamespace(stdout=f"LocalMediaDir={objects_dir}\n")
        if "fetch" in command:
            cache_path = mod._lfs_object_path(objects_dir, first_oid)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(b"corrupt")
            return SimpleNamespace(stdout="")
        pytest.fail(f"unexpected subprocess command: {command}")

    with pytest.raises(ValueError, match="failed size/SHA-256 verification"):
        mod.execute_approved_download(fx["repo"], fx["plan_path"], fx["split_path"],
            fx["inventory_path"], fx["original_split_path"], materialize=False, run=fake_run)

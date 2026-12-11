import csv
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_cremad_pairing.py"
spec = importlib.util.spec_from_file_location("audit_cremad_pairing", SCRIPT)
audit_module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit_module)


def _pointer(path: Path, payload: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{hashlib.sha256(payload).hexdigest()}\n"
        f"size {len(payload)}\n",
        encoding="ascii",
    )


def _repo(tmp_path: Path, actors=("1001", "1002", "1003", "1004", "1005", "1006")):
    (tmp_path / "VideoFlash").mkdir(parents=True)
    (tmp_path / "AudioWAV").mkdir()
    with (tmp_path / "VideoDemographics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ActorID", "Age"])
        writer.writeheader()
        for actor in actors:
            writer.writerow({"ActorID": actor, "Age": "30"})
    for actor in actors:
        for index in range(1, 6):
            stem = f"{actor}_IEO_HAP_{index:02d}"
            _pointer(tmp_path / "VideoFlash" / f"{stem}.flv", f"video-{stem}".encode())
            _pointer(tmp_path / "AudioWAV" / f"{stem}.wav", f"audio-{stem}".encode())
    return tmp_path


def test_exact_stem_pairs_counts_missing_counterparts_and_pointer_bytes(tmp_path):
    repo = _repo(tmp_path)
    video = repo / "VideoFlash" / "1001_EXTRA_HAP_01.flv"
    _pointer(video, b"extra-video")
    unmatched_audio = repo / "AudioWAV" / "1002_EXTRA_HAP_01.wav"
    _pointer(unmatched_audio, b"extra-audio")
    inventory, pairs, _ = audit_module.audit(repo)
    assert inventory["counts"]["actor_count"] == 6
    assert inventory["counts"]["exact_paired_sample_count"] == 30
    assert inventory["counts"]["unmatched_video_count"] == 1
    assert inventory["counts"]["unmatched_audio_count"] == 1
    assert inventory["counts"]["actors_with_at_least_five_pairs"] == 6
    assert inventory["media_file_inventory"][0]["lfs_object_sha256"]
    assert inventory["media_file_inventory"][0]["expected_or_actual_size_bytes"] > 0
    row = pairs[0]
    assert row["video_is_lfs_pointer"] is True
    assert row["audio_expected_size_bytes"] == len(b"audio-1001_IEO_HAP_01")
    assert row["both_media_downloaded"] is False


def test_actor_id_must_exist_in_demographics(tmp_path):
    repo = _repo(tmp_path, actors=("1001", "1002", "1003"))
    _pointer(repo / "VideoFlash" / "1099_IEO_HAP_01.flv", b"unexpected actor")
    with pytest.raises(ValueError, match="absent from VideoDemographics"):
        audit_module.audit(repo)


def test_pointer_parser_rejects_malformed_lfs_pointer(tmp_path):
    path = tmp_path / "bad.wav"
    path.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:xyz\nsize 12\n", encoding="ascii"
    )
    with pytest.raises(ValueError, match="Malformed Git LFS pointer"):
        audit_module.parse_pointer(path)


def test_split_is_actor_disjoint_and_reproducible():
    actors = [f"{1001 + i}" for i in range(30)]
    first = audit_module.deterministic_split(actors)
    assert first == audit_module.deterministic_split(list(reversed(actors)))
    assert set(first.values()) == {"train", "validation", "test"}
    assert len(first) == len(set(first)) == 30


def test_budget_subset_maximizes_count_and_covers_each_split():
    actors = ["a", "b", "c", "d", "e", "f"]
    splits = {"a": "train", "b": "train", "c": "validation", "d": "validation", "e": "test", "f": "test"}
    costs = {actor: 4 for actor in actors}
    selected = audit_module._subset_under_budget(actors, costs, splits, 20)
    assert len(selected) == 5
    assert {splits[a] for a in selected} == {"train", "validation", "test"}
    assert selected == audit_module._subset_under_budget(actors, costs, splits, 20)


def test_default_cli_only_audits_and_does_not_fetch_media(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "cremad")
    output = tmp_path / "outputs"
    monkeypatch.setattr(audit_module, "OUTPUT", output)
    monkeypatch.setattr("sys.argv", [str(SCRIPT), "--repo", str(repo)])
    monkeypatch.setattr(audit_module.subprocess, "run", lambda *a, **k: pytest.fail("unexpected download/clone"))
    assert audit_module.main() == 0
    assert (repo / "VideoFlash" / "1001_IEO_HAP_01.flv").read_text(encoding="ascii").startswith("version ")
    assert json.loads((output / "download_plan.json").read_text())["download_performed"] is False


def test_missing_metadata_is_explicitly_blocked_and_outputs_are_well_formed(tmp_path, monkeypatch):
    output = tmp_path / "outputs"
    monkeypatch.setattr(audit_module, "OUTPUT", output)
    monkeypatch.setattr("sys.argv", [str(SCRIPT), "--repo", str(tmp_path / "missing")])
    assert audit_module.main() == 2
    inventory = json.loads((output / "inventory.json").read_text())
    plan = json.loads((output / "download_plan.json").read_text())
    assert inventory["status"] == "BLOCKED_METADATA_MISSING"
    assert inventory["counts"]["exact_paired_sample_count"] is None
    assert plan["full_eligible"]["total_bytes"] is None


def test_decimal_budget_is_exact_and_rejects_invalid_values():
    assert audit_module._decimal_budget_bytes("1") == 1_000_000_000
    assert audit_module._decimal_budget_bytes("1.25") == 1_250_000_000
    for invalid in ("0", "-1", "0.0000000009", "NaN", "Infinity", "abc"):
        with pytest.raises(ValueError):
            audit_module._decimal_budget_bytes(invalid)


def test_actor_cost_uses_both_lfs_object_sizes(tmp_path):
    repo = _repo(tmp_path, actors=("1001", "1002", "1003"))
    inventory, _, _ = audit_module.audit(repo)
    actor = next(row for row in inventory["actors"] if row["actor_id"] == "1001")
    assert actor["estimated_required_download_bytes"] == (
        actor["video_expected_download_bytes"] + actor["audio_expected_download_bytes"]
    )
    assert actor["video_expected_download_bytes"] > 0
    assert actor["audio_expected_download_bytes"] > 0


def test_proportional_allocations_preserve_split_ratio_and_minimums():
    original = {"train": 63, "validation": 13, "test": 15}
    assert audit_module.allocate_proportional_counts(91, original) == original
    minimum_plan = audit_module.allocate_proportional_counts(23, original,
        minimums={"train": 15, "validation": 4, "test": 4})
    assert minimum_plan == {"train": 15, "validation": 4, "test": 4}
    assert audit_module.allocate_proportional_counts(22, original,
        minimums={"train": 15, "validation": 4, "test": 4}) is None


def test_optimizer_finds_maximum_feasible_count_and_keeps_identity_splits():
    assignments = {}
    for i in range(21): assignments[f"T{i:02d}"] = "train"
    for i in range(5): assignments[f"V{i:02d}"] = "validation"
    for i in range(4): assignments[f"X{i:02d}"] = "test"
    actors = list(assignments)
    costs = {actor: 100 for actor in actors}
    pairs = {actor: 8 for actor in actors}
    result = audit_module.select_maximum_actor_subset(actors, costs, pairs, assignments, 2_400)
    assert result is not None
    assert len(result["actor_ids"]) == 24
    assert result["total_bytes"] == 2_400
    assert result["remaining_budget_bytes"] == 0
    assert result["split_counts"] == {"train": 16, "validation": 4, "test": 4}
    next_check = next(row for row in result["higher_count_checks"] if row["actor_count"] == 25)
    assert next_check["minimum_cost_bytes_any_allocation"] == 2_500
    assert next_check["budget_feasible"] is False
    assert len(result["actor_ids"]) == len(set(result["actor_ids"]))
    for actor in result["actor_ids"]:
        assert assignments[actor] == next(split for split, ids in result["actor_ids_by_split"].items() if actor in ids)
        assert pairs[actor] >= 5


def test_optimizer_fails_closed_when_split_minima_are_impossible():
    assignments = {**{f"T{i}": "train" for i in range(20)},
                   **{f"V{i}": "validation" for i in range(3)},
                   **{f"X{i}": "test" for i in range(7)}}
    actors = list(assignments)
    result = audit_module.select_maximum_actor_subset(actors, {a: 1 for a in actors},
        {a: 5 for a in actors}, assignments, 100)
    assert result is None


def test_optimizer_rejects_actor_below_five_exact_pairs():
    assignments = {"a": "train", "b": "validation", "c": "test"}
    with pytest.raises(ValueError, match="fewer than five"):
        audit_module.select_maximum_actor_subset(list(assignments), {a: 1 for a in assignments},
            {"a": 5, "b": 4, "c": 5}, assignments, 100,
            minimums={"train": 1, "validation": 1, "test": 1})


def test_plan_only_cli_writes_only_new_files_and_never_calls_network(tmp_path, monkeypatch):
    output = tmp_path / "output"
    output.mkdir()
    originals = {name: output / name for name in ("inventory.json", "download_plan.json", "split_manifest.json")}
    for path in originals.values(): path.write_text('{"keep": true}', encoding="utf-8")
    before = {name: path.read_bytes() for name, path in originals.items()}
    assignment = {"1001": "train", "1002": "validation", "1003": "test"}
    plan = {"status": "PLAN_AVAILABLE", "max_budget_bytes": 1_000_000_000,
            "selected_actor_count": 3, "selected_paired_sample_count": 15,
            "train_validation_test_actor_counts": {"train": 1, "validation": 1, "test": 1},
            "video_bytes": 300, "audio_bytes": 300, "total_bytes": 600,
            "remaining_budget_bytes": 999_999_400, "selected_actor_ids": list(assignment),
            "constraints_satisfied": True, "media_downloaded": False}
    split_doc = {"assignments": assignment, "subset_actor_ids": list(assignment)}
    monkeypatch.setattr(audit_module, "OUTPUT", output)
    monkeypatch.setattr(audit_module, "build_plan_only", lambda *a: (copy.deepcopy(plan), copy.deepcopy(split_doc)))
    monkeypatch.setattr(audit_module.subprocess, "run", lambda *a, **k: pytest.fail("plan-only invoked subprocess"))
    monkeypatch.setattr("sys.argv", [str(SCRIPT), "--plan-only", "--max-gb", "1"])
    assert audit_module.main() == 0
    assert {name: path.read_bytes() for name, path in originals.items()} == before
    assert json.loads((output / "download_plan_1gb.json").read_text())["max_budget_bytes"] == 1_000_000_000
    assert json.loads((output / "split_manifest_1gb.json").read_text())["assignments"] == assignment

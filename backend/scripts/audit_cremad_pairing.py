"""Inventory CREMA-D metadata/LFS pointers and optionally fetch a budgeted subset.

Default operation is a read-only audit. It never downloads media. Metadata
cloning is opt-in with --clone-metadata; fetching LFS media is separately
opt-in with --download and is capped by --max-gb (5 GB by default).
"""
from __future__ import annotations

import argparse
import csv
import configparser
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO = ROOT / "data" / "external" / "CREMA-D"
OUTPUT = ROOT / "data" / "experiments" / "early_fusion_cremad_preparation"
APPROVED_PLAN_PATH = OUTPUT / "download_plan_1gb.json"
APPROVED_SPLIT_PATH = OUTPUT / "split_manifest_1gb.json"
ORIGINAL_SPLIT_PATH = OUTPUT / "split_manifest.json"
INVENTORY_PATH = OUTPUT / "inventory.json"
SEED = 20261119
MIN_PAIRS = 5
MAX_GB = 5.0
APPROVED_BYTE_CAP = 1_000_000_000
APPROVED_ACTOR_COUNT = 32
APPROVED_PAIR_COUNT = 2617
APPROVED_VIDEO_BYTES = 780_565_828
APPROVED_AUDIO_BYTES = 195_015_816
APPROVED_TOTAL_BYTES = 975_581_644
APPROVED_SPLIT_COUNTS = {"train": 22, "validation": 5, "test": 5}
APPROVED_ORIGIN = "https://github.com/CheyneyComputerScience/CREMA-D.git"
APPROVED_COMMIT = "1658cd342dff90010aa843eaeebd53610a08b1dc"
APPROVED_PLAN_SHA256 = "54c4ac2d5c59bd6ed6c2f233c5be7b4abda5fc62885aba2f1568ad63aa8e24e6"
APPROVED_SPLIT_SHA256 = "f01a2fa0a07b9e0d242696763772f5ec2eea6a21d1004fb5abe46b2c000749b6"
ORIGINAL_SPLIT_SHA256 = "e86b64fcb93369b3c72efbc5c25d6c9dd88e07273f5a0e279b8aad144e3c31bf"
APPROVED_INVENTORY_SHA256 = "9df6774a957112a16a964c0cbe07533145c833edd3058d15c0fdebbe6644f382"
GITHUB = "https://github.com/CheyneyComputerScience/CREMA-D.git"
GITLAB = "https://gitlab.com/cs-cooper-lab/crema-d-mirror.git"
POINTER_VERSION = "version https://git-lfs.github.com/spec/v1"
ACTOR_RE = re.compile(r"^(\d{4})")


def parse_pointer(path: Path) -> dict | None:
    """Return LFS pointer metadata, None for a materialized/non-pointer file."""
    try:
        with path.open("rb") as stream:
            data = stream.read(1024)
    except OSError:
        return None
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        return None
    if not text.startswith(POINTER_VERSION):
        return None
    oid = re.search(r"(?m)^oid sha256:([0-9a-f]{64})\r?$", text)
    size = re.search(r"(?m)^size (\d+)\r?$", text)
    if not oid or not size:
        raise ValueError(f"Malformed Git LFS pointer: {path}")
    return {"sha256": oid.group(1), "size_bytes": int(size.group(1))}


def _stem_actor(path: Path) -> tuple[str, str]:
    stem = path.stem
    match = ACTOR_RE.match(stem)
    if not match:
        raise ValueError(f"Filename has no leading four-digit Actor ID: {path.name}")
    return stem, match.group(1)


def _media_records(directory: Path, extensions: set[str], known_actors: set[str]) -> list[dict]:
    records = []
    seen_stems: set[str] = set()
    if not directory.is_dir():
        return records
    for path in sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions):
        stem, actor = _stem_actor(path)
        if stem in seen_stems:
            raise ValueError(f"Duplicate exact filename stem in {directory.name}: {stem}")
        seen_stems.add(stem)
        if actor not in known_actors:
            raise ValueError(f"Actor ID {actor} in {path.name} is absent from VideoDemographics.csv")
        pointer = parse_pointer(path)
        records.append({"stem": stem, "actor_id": actor, "path": path, "is_lfs_pointer": pointer is not None,
                        "expected_size_bytes": pointer["size_bytes"] if pointer else path.stat().st_size,
                        "lfs_sha256": pointer["sha256"] if pointer else None})
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_split(actors: list[str], seed: int = SEED) -> dict[str, str]:
    ids = sorted(set(actors))
    shuffled = ids[:]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * .70)
    n_val = int(n * .15)
    # Assign the remainder to test, ensuring non-empty partitions where possible.
    if n >= 3:
        n_train = max(1, min(n - 2, n_train))
        n_val = max(1, min(n - n_train - 1, n_val))
    assignment = {}
    for actor in shuffled[:n_train]: assignment[actor] = "train"
    for actor in shuffled[n_train:n_train+n_val]: assignment[actor] = "validation"
    for actor in shuffled[n_train+n_val:]: assignment[actor] = "test"
    return assignment


def _subset_under_budget(actors: list[str], costs: dict[str, int], splits: dict[str, str], budget: int) -> list[str]:
    """Maximum-cardinality deterministic subset with at least one actor per split."""
    # For each cardinality/presence mask retain the cheapest exact subset.
    # This is bounded by O(actors^2 * 8), unlike enumerating all subsets.
    bit = {"train": 1, "validation": 2, "test": 4}
    states: dict[tuple[int, int], tuple[int, tuple[str, ...]]] = {(0, 0): (0, ())}
    for actor in sorted(actors):
        cost = costs[actor]
        updated = dict(states)
        for (count, mask), (used, chosen) in states.items():
            total = used + cost
            key = (count + 1, mask | bit[splits[actor]])
            candidate = chosen + (actor,)
            current = updated.get(key)
            if current is None or (total, candidate) < current:
                updated[key] = (total, candidate)
        states = updated
    candidates = [(count, used, chosen) for (count, mask), (used, chosen) in states.items()
                  if used <= budget and mask == 7]
    if not candidates:
        return []
    return list(min(candidates, key=lambda x: (-x[0], x[1], x[2]))[2])


def allocate_proportional_counts(total: int, original_counts: dict[str, int], *,
                                 minimums: dict[str, int] | None = None) -> dict[str, int] | None:
    """Choose integer split sizes nearest to the original proportions.

    Squared deviation from each proportional quota is minimized. Stable ties
    favor more train, then validation, then test identities.
    """
    names = ("train", "validation", "test")
    minimums = minimums or {name: 0 for name in names}
    if total < sum(minimums.get(name, 0) for name in names):
        return None
    original_total = sum(original_counts[name] for name in names)
    quotas = {name: total * original_counts[name] / original_total for name in names}
    candidates = []
    for train in range(minimums.get("train", 0), total + 1):
        for validation in range(minimums.get("validation", 0), total - train + 1):
            test = total - train - validation
            if test < minimums.get("test", 0):
                continue
            counts = {"train": train, "validation": validation, "test": test}
            error = sum((counts[name] - quotas[name]) ** 2 for name in names)
            candidates.append((error, -train, -validation, -test, counts))
    if not candidates:
        return None
    return min(candidates, key=lambda row: row[:4])[4]


def select_maximum_actor_subset(eligible_actors: list[str], costs: dict[str, int],
                                pair_counts: dict[str, int], assignments: dict[str, str],
                                budget_bytes: int, *,
                                minimums: dict[str, int] | None = None) -> dict | None:
    """Maximize actor count under budget and split minima.

    For each total, evaluate all feasible integer allocations across the saved
    splits. Within each allocation, the cheapest exact number of identities
    in each split is the minimum-cost choice. Return the largest feasible
    total; among its feasible allocations, minimize deviation from the saved
    proportions, then total cost, then deterministic split/ID tie-breaks.
    """
    minimums = minimums or {"train": 15, "validation": 4, "test": 4}
    eligible = sorted(set(eligible_actors))
    if len(eligible) != len(eligible_actors):
        raise ValueError("Eligible Actor IDs contain duplicates")
    if any(pair_counts.get(actor, 0) < MIN_PAIRS for actor in eligible):
        raise ValueError("Eligible actor input contains fewer than five exact paired samples")
    if any(not isinstance(costs.get(actor), int) or costs[actor] < 0 for actor in eligible):
        raise ValueError("Actor costs must be non-negative integer byte counts")
    if any(actor not in assignments for actor in eligible):
        raise ValueError("Every eligible Actor ID must have an original split assignment")
    if any(assignments[a] not in {"train", "validation", "test"} for a in eligible):
        raise ValueError("Unknown identity split label")
    original_counts = {name: sum(assignments[a] == name for a in eligible) for name in ("train", "validation", "test")}
    min_total = sum(minimums.values())
    original_total = sum(original_counts.values())
    available_by_split = {
        split: sorted((a for a in eligible if assignments[a] == split), key=lambda a: (costs[a], a))
        for split in ("train", "validation", "test")
    }
    higher_count_checks = []
    for total in range(len(eligible), min_total - 1, -1):
        quotas = {split: total * original_counts[split] / original_total for split in original_counts}
        feasible_allocations = []
        min_any_cost = None
        allocations_evaluated = 0
        for train_count in range(minimums["train"], min(total, original_counts["train"]) + 1):
            max_validation = min(original_counts["validation"], total - train_count - minimums["test"])
            for validation_count in range(minimums["validation"], max_validation + 1):
                test_count = total - train_count - validation_count
                if test_count < minimums["test"] or test_count > original_counts["test"]:
                    continue
                split_counts = {"train": train_count, "validation": validation_count, "test": test_count}
                chosen_by_split = {split: available_by_split[split][:split_counts[split]]
                                   for split in ("train", "validation", "test")}
                selected = [a for split in ("train", "validation", "test") for a in chosen_by_split[split]]
                total_cost = sum(costs[a] for a in selected)
                allocations_evaluated += 1
                min_any_cost = total_cost if min_any_cost is None else min(min_any_cost, total_cost)
                deviation = sum((split_counts[s] - quotas[s]) ** 2 for s in split_counts)
                if total_cost <= budget_bytes:
                    feasible_allocations.append((deviation, total_cost,
                        -split_counts["train"], -split_counts["validation"], tuple(selected),
                        split_counts, chosen_by_split, selected))
        higher_count_checks.append({"actor_count": total, "allocations_evaluated": allocations_evaluated,
            "minimum_cost_bytes_any_allocation": min_any_cost,
            "budget_feasible": bool(feasible_allocations)})
        if feasible_allocations:
            _, total_cost, _, _, _, split_counts, selected_by_split, selected = min(
                feasible_allocations, key=lambda row: row[:5])
            return {"actor_ids": selected, "actor_ids_by_split": selected_by_split,
                    "split_counts": split_counts, "total_bytes": total_cost,
                    "video_bytes": None, "audio_bytes": None,
                    "paired_sample_count": sum(pair_counts[a] for a in selected),
                    "remaining_budget_bytes": budget_bytes - total_cost,
                    "budget_satisfied": True, "higher_count_checks": higher_count_checks}
    return None


def _decimal_budget_bytes(value: str) -> int:
    try:
        decimal_gb = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("--max-gb must be a positive decimal number") from exc
    if not decimal_gb.is_finite() or decimal_gb <= 0:
        raise ValueError("--max-gb must be a positive finite decimal number")
    byte_cap = int((decimal_gb * Decimal(1_000_000_000)).to_integral_value(rounding=ROUND_FLOOR))
    if byte_cap < 1:
        raise ValueError("--max-gb must represent at least one byte")
    return byte_cap


def build_plan_only(repo: Path, inventory_path: Path, split_path: Path, budget_bytes: int) -> tuple[dict, dict]:
    """Read only the local CREMA metadata/pointers and original split files."""
    if budget_bytes <= 0:
        raise ValueError("Budget must be a positive number of bytes")
    original_inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    original_split = json.loads(split_path.read_text(encoding="utf-8"))
    if original_inventory.get("status") != "AUDIT_COMPLETE_METADATA_ONLY":
        raise ValueError("Existing CREMA-D inventory is not a completed pointer audit")
    assignments = original_split.get("assignments")
    eligible = original_split.get("eligible_actor_ids")
    if not isinstance(assignments, dict) or not isinstance(eligible, list):
        raise ValueError("Existing split manifest is missing assignments or eligible_actor_ids")
    if len(assignments) != len(set(assignments)) or len(eligible) != len(set(eligible)):
        raise ValueError("Existing split manifest contains duplicate Actor IDs")
    if set(assignments.values()) - {"train", "validation", "test"}:
        raise ValueError("Existing split manifest contains an unknown split")
    if set(eligible) - set(assignments):
        raise ValueError("Eligible Actor IDs are absent from the existing split assignments")

    observed, pairs, state = audit(repo, seed=original_split.get("seed", SEED), budget_bytes=budget_bytes)
    if observed.get("status") != "AUDIT_COMPLETE_METADATA_ONLY":
        raise ValueError("Local CREMA-D pointer inventory is unavailable")
    if observed["counts"].get("materialized_media_file_count") != 0:
        raise ValueError("Plan-only requires the verified all-pointer, zero-materialized-media state")
    if observed["counts"].get("lfs_pointer_file_count") != 14884:
        raise ValueError("Expected all 14,884 VideoFlash/AudioWAV entries to remain LFS pointers")
    if set(assignments) != {a["actor_id"] for a in observed["actors"]}:
        raise ValueError("Existing split assignments do not cover exactly the local demographics Actor IDs")
    if assignments != state["assignment"]:
        raise ValueError("Current deterministic split differs from the saved split; refusing to change assignments")
    if set(eligible) != set(state["eligible"]):
        raise ValueError("Eligible Actor IDs differ from the saved split manifest")
    old_counts = original_inventory.get("counts", {})
    for key in ("actor_count", "video_file_count", "wav_file_count", "exact_paired_sample_count",
                "unmatched_video_count", "unmatched_audio_count", "actors_with_at_least_five_pairs",
                "lfs_pointer_file_count", "materialized_media_file_count"):
        if old_counts.get(key) != observed["counts"].get(key):
            raise ValueError(f"Local pointer audit disagrees with preserved inventory field {key}")

    actor_rows = {row["actor_id"]: row for row in observed["actors"]}
    costs = {a: actor_rows[a]["estimated_required_download_bytes"] for a in eligible}
    pair_counts = {a: actor_rows[a]["matched_stem_count"] for a in eligible}
    selection = select_maximum_actor_subset(eligible, costs, pair_counts, assignments, budget_bytes)
    if selection is None:
        plan = {"status": "NO_FEASIBLE_SELECTION", "max_budget_bytes": budget_bytes,
                "budget_unit": "decimal bytes", "selected_actor_ids": [], "selected_actor_count": 0,
                "selected_paired_sample_count": 0, "video_bytes": 0, "audio_bytes": 0,
                "total_bytes": 0, "remaining_budget_bytes": budget_bytes,
                "train_validation_test_actor_counts": {"train": 0, "validation": 0, "test": 0},
                "actor_ids_by_split": {"train": [], "validation": [], "test": []},
                "per_actor_cost_breakdown": [], "optimization_method": "Proportional integer split allocation and minimum-cost exact selection per original split; Actor ID tie-break.",
                "constraints_satisfied": False, "budget_satisfied": False, "media_downloaded": False,
                "reason": "No selection satisfies the budget and minimum 15/4/4 split counts."}
        subset_ids = []
        split_counts = plan["train_validation_test_actor_counts"]
        by_split = plan["actor_ids_by_split"]
        selected_rows = []
    else:
        subset_ids = selection["actor_ids"]
        selected_set = set(subset_ids)
        videos = [r for r in observed["media_file_inventory"] if r["media_kind"] == "video" and r["actor_id"] in selected_set]
        audios = [r for r in observed["media_file_inventory"] if r["media_kind"] == "audio" and r["actor_id"] in selected_set]
        video_bytes = sum(r["expected_or_actual_size_bytes"] for r in videos)
        audio_bytes = sum(r["expected_or_actual_size_bytes"] for r in audios)
        total_bytes = video_bytes + audio_bytes
        if total_bytes != selection["total_bytes"] or total_bytes > budget_bytes:
            raise AssertionError("Selected video/audio costs do not reconcile with the strict byte budget")
        selection["video_bytes"] = video_bytes
        selection["audio_bytes"] = audio_bytes
        split_counts = selection["split_counts"]
        by_split = selection["actor_ids_by_split"]
        selected_rows = [{"actor_id": a, "split": assignments[a],
            "matched_sample_count": pair_counts[a],
            "video_bytes": actor_rows[a]["video_expected_download_bytes"],
            "audio_bytes": actor_rows[a]["audio_expected_download_bytes"],
            "total_bytes": costs[a]} for a in subset_ids]
        plan = {"status": "PLAN_AVAILABLE", "max_budget_bytes": budget_bytes,
            "budget_unit": "decimal bytes", "selected_actor_ids": subset_ids,
            "selected_actor_count": len(subset_ids),
            "selected_paired_sample_count": selection["paired_sample_count"],
            "video_bytes": video_bytes, "audio_bytes": audio_bytes,
            "total_bytes": total_bytes, "remaining_budget_bytes": budget_bytes - total_bytes,
            "train_validation_test_actor_counts": split_counts,
            "original_train_validation_test_actor_counts": original_split.get("identity_counts"),
            "selected_split_proportions": {s: split_counts[s] / len(subset_ids) for s in split_counts},
            "actor_ids_by_split": by_split,
            "per_actor_cost_breakdown": selected_rows,
            "optimization_method": "Search total actor counts from highest to lowest; enumerate feasible split-count allocations with minimum 15/4/4, choose the minimum-cost exact actors per split, then among budget-feasible allocations minimize squared deviation from the saved split ratios. Actor IDs break equal-cost actor ties.",
            "constraints_satisfied": (split_counts["train"] >= 15 and split_counts["validation"] >= 4 and split_counts["test"] >= 4
                and len(set(subset_ids)) == len(subset_ids) and set(subset_ids) <= set(eligible)
                and all(pair_counts[a] >= MIN_PAIRS for a in subset_ids)
                and total_bytes <= budget_bytes),
            "budget_satisfied": total_bytes <= budget_bytes,
            "selected_actor_ids_unique": len(set(subset_ids)) == len(subset_ids),
            "selected_actors_all_eligible": set(subset_ids) <= set(eligible),
            "selected_splits_disjoint": (sum(len(ids) for ids in by_split.values()) == len(subset_ids)
                and set(a for ids in by_split.values() for a in ids) == set(subset_ids)),
            "preserved_original_split_assignments": True,
            "higher_count_checks": selection["higher_count_checks"],
            "next_higher_count_minimum_cost_bytes": next((c.get("minimum_cost_bytes_any_allocation")
                for c in selection["higher_count_checks"] if c["actor_count"] == len(subset_ids) + 1), None),
            "media_downloaded": False,
            "materialized_media_file_count_before": observed["counts"]["materialized_media_file_count"],
            "materialized_media_file_count_after": 0}
    split_output = {"status": plan["status"], "seed": original_split.get("seed", SEED),
        "method": original_split.get("method"), "assignments": assignments,
        "eligible_actor_ids": eligible, "original_identity_counts": original_split.get("identity_counts"),
        "subset_actor_ids": subset_ids, "subset_actor_ids_by_split": by_split,
        "subset_identity_counts": split_counts,
        "assignments_preserved_exactly": True, "media_downloaded": False}
    return plan, split_output


def audit(repo: Path, seed: int = SEED, budget_bytes: int = int(MAX_GB * 1_000_000_000)) -> tuple[dict, list[dict], dict]:
    demographics_path = repo / "VideoDemographics.csv"
    if not demographics_path.is_file():
        blocked_plan = {"status": "BLOCKED_METADATA_UNAVAILABLE", "max_budget_bytes": budget_bytes,
                        "download_performed": False,
                        "full_eligible": {"actor_count": None, "matched_sample_count": None,
                            "video_bytes": None, "audio_bytes": None, "total_bytes": None,
                            "train_validation_test_identity_counts": None},
                        "budgeted_subset": {"actor_count": None, "matched_sample_count": None,
                            "video_bytes": None, "audio_bytes": None, "total_bytes": None,
                            "train_validation_test_identity_counts": None},
                        "reason": "Exact LFS sizes and paired stems require the local official pointer tree."}
        return ({"status": "BLOCKED_METADATA_MISSING", "repo_path": str(repo),
                 "reason": "VideoDemographics.csv is unavailable; run the explicit metadata clone step.",
                 "sources": {"official_github": GITHUB, "documented_gitlab_mirror": GITLAB},
                 "official_readme_reference_counts": {"actors": 91, "original_clips": 7442,
                     "note": "Official README expectations only; not locally verified from the clone."},
                 "acquisition_tools": {"git_available": shutil.which("git") is not None,
                     "git_lfs_available": shutil.which("git-lfs") is not None},
                 "clone_available": repo.exists(), "actors": [], "counts": {
                     "actor_count": None, "video_file_count": None, "wav_file_count": None,
                     "exact_paired_sample_count": None, "unmatched_video_count": None,
                     "unmatched_audio_count": None, "actors_with_at_least_five_pairs": None}}, [],
                {"assignment": {}, "eligible": [], "subset": [], "plan": blocked_plan})
    with demographics_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or "ActorID" not in rows[0]:
        raise ValueError("VideoDemographics.csv must contain an ActorID column and at least one data row")
    actors = sorted({str(row["ActorID"]).strip().zfill(4) for row in rows})
    if any(not re.fullmatch(r"\d{4}", actor) for actor in actors):
        raise ValueError("VideoDemographics.csv contains an invalid ActorID")
    known = set(actors)
    videos = _media_records(repo / "VideoFlash", {".flv"}, known)
    audios = _media_records(repo / "AudioWAV", {".wav"}, known)
    video_by = {r["stem"]: r for r in videos}
    audio_by = {r["stem"]: r for r in audios}
    common = sorted(video_by.keys() & audio_by.keys())
    assignment = deterministic_split(actors, seed)
    counts: dict[str, dict] = {a: {"actor_id": a, "video_file_count": 0, "wav_file_count": 0,
        "matched_stem_count": 0, "unmatched_video_count": 0, "unmatched_audio_count": 0,
        "video_expected_download_bytes": 0, "audio_expected_download_bytes": 0,
        "estimated_required_download_bytes": 0, "split": assignment[a]} for a in actors}
    for record in videos:
        counts[record["actor_id"]]["video_file_count"] += 1
        counts[record["actor_id"]]["video_expected_download_bytes"] += record["expected_size_bytes"]
        counts[record["actor_id"]]["estimated_required_download_bytes"] += record["expected_size_bytes"]
    for record in audios:
        counts[record["actor_id"]]["wav_file_count"] += 1
        counts[record["actor_id"]]["audio_expected_download_bytes"] += record["expected_size_bytes"]
        counts[record["actor_id"]]["estimated_required_download_bytes"] += record["expected_size_bytes"]
    for stem in common:
        counts[video_by[stem]["actor_id"]]["matched_stem_count"] += 1
    for stem in video_by.keys() - audio_by.keys(): counts[video_by[stem]["actor_id"]]["unmatched_video_count"] += 1
    for stem in audio_by.keys() - video_by.keys(): counts[audio_by[stem]["actor_id"]]["unmatched_audio_count"] += 1
    eligible = [a for a in actors if counts[a]["matched_stem_count"] >= MIN_PAIRS]
    for actor in actors:
        meets_minimum = actor in eligible
        counts[actor]["eligible_min_five_pairs"] = meets_minimum
        counts[actor]["eligibility_reason"] = (
            "eligible: at least five exact matched stems" if meets_minimum else
            f"excluded from download plan: {counts[actor]['matched_stem_count']} exact matched stems; five required"
        )
    splits = assignment
    costs = {a: counts[a]["estimated_required_download_bytes"] for a in eligible}
    subset = _subset_under_budget(eligible, costs, splits, budget_bytes)
    pairs = []
    for stem in common:
        vr, ar = video_by[stem], audio_by[stem]
        actor = vr["actor_id"]
        pairs.append({"actor_id": actor, "stem": stem,
            "video_path": vr["path"].relative_to(repo).as_posix(), "audio_path": ar["path"].relative_to(repo).as_posix(),
            "split": assignment[actor], "video_is_lfs_pointer": vr["is_lfs_pointer"],
            "audio_is_lfs_pointer": ar["is_lfs_pointer"], "video_expected_size_bytes": vr["expected_size_bytes"],
            "audio_expected_size_bytes": ar["expected_size_bytes"], "video_lfs_sha256": vr["lfs_sha256"],
            "audio_lfs_sha256": ar["lfs_sha256"],
            "both_media_downloaded": not vr["is_lfs_pointer"] and not ar["is_lfs_pointer"]})
    pointer_files = sum(r["is_lfs_pointer"] for r in videos + audios)
    downloaded_files = len(videos) + len(audios) - pointer_files
    split_counts = {name: sum(assignment[a] == name for a in actors) for name in ("train", "validation", "test")}
    eligible_split_counts = {name: sum(a in eligible and assignment[a] == name for a in actors) for name in ("train", "validation", "test")}
    subset_split_counts = {name: sum(assignment[a] == name for a in subset) for name in ("train", "validation", "test")}
    file_inventory = []
    for media_kind, records in (("video", videos), ("audio", audios)):
        for record in records:
            file_inventory.append({"actor_id": record["actor_id"],
                "relative_path": record["path"].relative_to(repo).as_posix(),
                "media_kind": media_kind, "is_lfs_pointer": record["is_lfs_pointer"],
                "lfs_object_sha256": record["lfs_sha256"],
                "expected_or_actual_size_bytes": record["expected_size_bytes"]})
    inventory = {"status": "AUDIT_COMPLETE_METADATA_ONLY", "repo_path": str(repo), "split_seed": seed,
        "demographics_csv_sha256": _sha256(demographics_path),
        "sources": {"official_github": GITHUB, "documented_gitlab_mirror": GITLAB},
        "official_readme_reference_counts": {"actors": 91, "original_clips": 7442,
            "note": "Official README reference totals; local file counts below come from the clone."},
        "acquisition_tools": {"git_available": shutil.which("git") is not None,
            "git_lfs_available": shutil.which("git-lfs") is not None},
        "minimum_pairs_for_reference_plus_probe": MIN_PAIRS,
        "counts": {"actor_count": len(actors), "video_file_count": len(videos), "wav_file_count": len(audios),
            "exact_paired_sample_count": len(common),
            "unmatched_video_count": len(video_by.keys() - audio_by.keys()),
            "unmatched_audio_count": len(audio_by.keys() - video_by.keys()),
            "actors_with_at_least_five_pairs": len(eligible), "lfs_pointer_file_count": pointer_files,
            "materialized_media_file_count": downloaded_files,
            "fully_materialized_pair_count": sum(p["both_media_downloaded"] for p in pairs)},
        "split_identity_counts": split_counts, "eligible_split_identity_counts": eligible_split_counts,
        "subset_split_identity_counts": subset_split_counts,
        "files_are_media_decoded": False,
        "warning": "LFS pointer metadata verifies expected object IDs/sizes only; no decode, face, speech, or embedding quality has been assessed.",
        "actors": list(counts.values()), "media_file_inventory": file_inventory}
    plan = {"status": "PLAN_AVAILABLE", "max_budget_bytes": budget_bytes, "max_budget_decimal_gb": budget_bytes / 1e9,
        "full_eligible": {"actor_count": len(eligible), "actor_ids": eligible,
            "matched_sample_count": sum(counts[a]["matched_stem_count"] for a in eligible),
            "video_bytes": sum(r["expected_size_bytes"] for r in videos if r["actor_id"] in eligible),
            "audio_bytes": sum(r["expected_size_bytes"] for r in audios if r["actor_id"] in eligible),
            "total_bytes": sum(costs.values()), "train_validation_test_identity_counts": eligible_split_counts,
            "budget_exceeded": sum(costs.values()) > budget_bytes},
        "budgeted_subset": {"actor_count": len(subset), "actor_ids": subset,
            "matched_sample_count": sum(counts[a]["matched_stem_count"] for a in subset),
            "video_bytes": sum(r["expected_size_bytes"] for r in videos if r["actor_id"] in subset),
            "audio_bytes": sum(r["expected_size_bytes"] for r in audios if r["actor_id"] in subset),
            "total_bytes": sum(costs[a] for a in subset), "train_validation_test_identity_counts": subset_split_counts,
            "budget_exceeded": sum(costs[a] for a in subset) > budget_bytes,
            "selection": "maximum actor count under budget with at least one actor from each preassigned split; ties use lexical Actor IDs"},
        "measurement_scope": "VideoFlash and AudioWAV for selected actors only; all files for each selected actor are included, including unmatched counterparts.",
        "download_performed": False}
    return inventory, pairs, {"assignment": assignment, "eligible": eligible, "subset": subset, "plan": plan}


def clone_metadata(repo: Path) -> None:
    if repo.exists() and any(repo.iterdir()):
        raise RuntimeError(f"Refusing to clone over non-empty directory: {repo}")
    if not shutil.which("git"):
        raise RuntimeError("Git is not installed or not on PATH; metadata clone blocked.")
    repo.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for remote in (GITHUB, GITLAB):
        env = os.environ.copy()
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
        try:
            subprocess.run(["git", "clone", "--depth", "1", remote, str(repo)], check=True, env=env)
            return
        except subprocess.CalledProcessError as exc:
            last = exc
            if repo.exists(): shutil.rmtree(repo)
    raise RuntimeError(f"Metadata-only clone failed from GitHub and GitLab: {last}")


def fetch_subset(repo: Path, plan: dict, max_bytes: int) -> None:
    subset = plan["budgeted_subset"]
    if subset["actor_count"] == 0:
        raise RuntimeError("No subset can fit the budget while retaining train/validation/test identities.")
    if subset["total_bytes"] > max_bytes:
        raise RuntimeError("Selected subset exceeds --max-gb; no LFS fetch was started.")
    if not shutil.which("git") or not shutil.which("git-lfs"):
        raise RuntimeError("Git and Git LFS must both be installed before downloading.")
    patterns = []
    for actor in subset["actor_ids"]:
        patterns.extend((f"VideoFlash/{actor}_*.flv", f"AudioWAV/{actor}_*.wav", f"AudioWAV/{actor}_*.WAV"))
    include = ",".join(patterns)
    # fetch is resumable: Git LFS reuses verified objects already in its cache.
    subprocess.run(["git", "-C", str(repo), "lfs", "fetch", "origin", "HEAD", f"--include={include}", "--exclude="], check=True)
    subprocess.run(["git", "-C", str(repo), "lfs", "checkout"], check=True)


def write_outputs(repo: Path, inventory: dict, pairs: list[dict], state: dict) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    fields = ["actor_id", "stem", "video_path", "audio_path", "split", "video_is_lfs_pointer", "audio_is_lfs_pointer",
              "video_expected_size_bytes", "audio_expected_size_bytes", "video_lfs_sha256", "audio_lfs_sha256", "both_media_downloaded"]
    with (OUTPUT / "paired_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(pairs)
    split_doc = {"status": inventory["status"], "seed": SEED, "method": "sorted Actor IDs shuffled with Python random.Random(seed); 70/15/15 actor-level split",
        "assignments": state.get("assignment", {}), "eligible_actor_ids": state.get("eligible", []),
        "eligibility_exclusions": {a["actor_id"]: a["eligibility_reason"] for a in inventory.get("actors", [])
                                   if not a.get("eligible_min_five_pairs", False)},
        "subset_actor_ids": state.get("subset", []), "identity_counts": inventory.get("eligible_split_identity_counts")}
    (OUTPUT / "split_manifest.json").write_text(json.dumps(split_doc, indent=2), encoding="utf-8")
    (OUTPUT / "download_plan.json").write_text(json.dumps(state["plan"], indent=2), encoding="utf-8")


def _load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read valid JSON manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Manifest must contain a JSON object: {path}")
    return value


def validate_approved_plan_files(plan_path: Path, split_path: Path,
                                 original_split_path: Path | None = None) -> tuple[dict, dict, list[str]]:
    """Validate the approved contract and cross-check both split manifests."""
    if _sha256(plan_path) != APPROVED_PLAN_SHA256:
        raise ValueError("Approved 1 GB download plan SHA-256 changed")
    if _sha256(split_path) != APPROVED_SPLIT_SHA256:
        raise ValueError("Approved 1 GB split manifest SHA-256 changed")
    plan = _load_json(plan_path)
    split = _load_json(split_path)
    required_plan = {
        "status": "PLAN_AVAILABLE", "max_budget_bytes": APPROVED_BYTE_CAP,
        "selected_actor_count": APPROVED_ACTOR_COUNT,
        "selected_paired_sample_count": APPROVED_PAIR_COUNT,
        "video_bytes": APPROVED_VIDEO_BYTES, "audio_bytes": APPROVED_AUDIO_BYTES,
        "total_bytes": APPROVED_TOTAL_BYTES,
        "remaining_budget_bytes": APPROVED_BYTE_CAP - APPROVED_TOTAL_BYTES,
        "train_validation_test_actor_counts": APPROVED_SPLIT_COUNTS,
        "constraints_satisfied": True, "budget_satisfied": True,
        "selected_actor_ids_unique": True, "selected_actors_all_eligible": True,
        "selected_splits_disjoint": True, "preserved_original_split_assignments": True,
        "media_downloaded": False,
    }
    for key, expected in required_plan.items():
        if plan.get(key) != expected:
            raise ValueError(f"Approved plan contract mismatch for {key}: expected {expected!r}, got {plan.get(key)!r}")
    actor_ids = plan.get("selected_actor_ids")
    if not isinstance(actor_ids, list) or len(actor_ids) != APPROVED_ACTOR_COUNT:
        raise ValueError("Approved plan must contain exactly 32 selected Actor IDs")
    if len(actor_ids) != len(set(actor_ids)) or any(not re.fullmatch(r"\d{4}", str(a)) for a in actor_ids):
        raise ValueError("Approved Actor IDs must be unique four-digit strings")
    grouped = plan.get("actor_ids_by_split")
    if not isinstance(grouped, dict) or set(grouped) != set(APPROVED_SPLIT_COUNTS):
        raise ValueError("Approved plan has invalid split-group fields")
    flat_grouped = []
    for split_name, expected_count in APPROVED_SPLIT_COUNTS.items():
        ids = grouped.get(split_name)
        if not isinstance(ids, list) or len(ids) != expected_count or len(ids) != len(set(ids)):
            raise ValueError(f"Approved {split_name} Actor ID list does not match the required count")
        if any(plan_actor not in actor_ids for plan_actor in ids):
            raise ValueError(f"Approved {split_name} list contains an unselected Actor ID")
        flat_grouped.extend(ids)
    if len(flat_grouped) != len(set(flat_grouped)) or set(flat_grouped) != set(actor_ids):
        raise ValueError("Approved plan split groups overlap or do not cover exactly the selected actors")
    # Require the plan order to be the explicit concatenation of its split groups.
    if actor_ids != flat_grouped:
        raise ValueError("Approved selected_actor_ids order does not match the split-group manifest")

    if (split.get("status") != "PLAN_AVAILABLE" or split.get("assignments_preserved_exactly") is not True
            or split.get("media_downloaded") is not False or split.get("seed") != SEED):
        raise ValueError("Approved split manifest is not marked as preserved and available")
    if split.get("subset_actor_ids") != actor_ids:
        raise ValueError("Approved plan and split manifest selected Actor IDs differ")
    eligible_actor_ids = split.get("eligible_actor_ids")
    if (not isinstance(eligible_actor_ids, list) or len(eligible_actor_ids) != len(set(eligible_actor_ids))
            or not set(actor_ids) <= set(eligible_actor_ids)):
        raise ValueError("Approved plan includes an actor outside the saved eligible identity list")
    if split.get("subset_actor_ids_by_split") != grouped or split.get("subset_identity_counts") != APPROVED_SPLIT_COUNTS:
        raise ValueError("Approved plan and split manifest split groups/counts differ")
    assignments = split.get("assignments")
    if not isinstance(assignments, dict) or any(assignments.get(a) != group for group, ids in grouped.items() for a in ids):
        raise ValueError("Approved selected Actor IDs do not retain their saved identity split")
    breakdown = plan.get("per_actor_cost_breakdown")
    if not isinstance(breakdown, list) or len(breakdown) != APPROVED_ACTOR_COUNT:
        raise ValueError("Approved plan must have one cost row per selected actor")
    by_actor = {row.get("actor_id"): row for row in breakdown if isinstance(row, dict)}
    if len(by_actor) != APPROVED_ACTOR_COUNT or set(by_actor) != set(actor_ids):
        raise ValueError("Per-actor cost rows are missing, duplicated, or include an unselected actor")
    if sum(row.get("matched_sample_count", 0) for row in breakdown) != APPROVED_PAIR_COUNT:
        raise ValueError("Per-actor paired sample counts do not sum to 2,617")
    if sum(row.get("video_bytes", 0) for row in breakdown) != APPROVED_VIDEO_BYTES:
        raise ValueError("Per-actor video bytes do not sum to the approved video total")
    if sum(row.get("audio_bytes", 0) for row in breakdown) != APPROVED_AUDIO_BYTES:
        raise ValueError("Per-actor WAV bytes do not sum to the approved audio total")
    for actor, row in by_actor.items():
        if row.get("split") != assignments[actor] or row.get("total_bytes") != row.get("video_bytes", 0) + row.get("audio_bytes", 0):
            raise ValueError(f"Invalid per-actor split or cost for Actor ID {actor}")
        if row.get("matched_sample_count", 0) < MIN_PAIRS:
            raise ValueError(f"Actor ID {actor} has fewer than five paired samples")
    if original_split_path is not None:
        if not original_split_path.is_file():
            raise ValueError("Preserved original split manifest is missing")
        if _sha256(original_split_path) != ORIGINAL_SPLIT_SHA256:
            raise ValueError("Preserved original split manifest SHA-256 changed")
        original = _load_json(original_split_path)
        if original.get("assignments") != assignments:
            raise ValueError("Approved split assignment map differs from the preserved original split")
        if original.get("seed") != split.get("seed"):
            raise ValueError("Approved split seed differs from the preserved original split")
    return plan, split, actor_ids


def validate_selected_pointer_files(repo: Path, plan: dict, inventory_path: Path) -> dict:
    """Verify exact selected paths, LFS pointers, stems, hashes, and byte totals."""
    if _sha256(inventory_path) != APPROVED_INVENTORY_SHA256:
        raise ValueError("Verified CREMA-D inventory SHA-256 changed")
    inventory = _load_json(inventory_path)
    if inventory.get("status") != "AUDIT_COMPLETE_METADATA_ONLY":
        raise ValueError("Original metadata inventory is unavailable or incomplete")
    records = inventory.get("media_file_inventory")
    if not isinstance(records, list):
        raise ValueError("Inventory lacks the per-file LFS object manifest")
    expected = {}
    for record in records:
        path = record.get("relative_path")
        if not path or path in expected:
            raise ValueError("Inventory has a missing or duplicate media path")
        expected[path] = record
    selected = set(plan["selected_actor_ids"])
    actual_video: dict[str, dict] = {}
    actual_audio: dict[str, dict] = {}
    unexpected_paths = []
    for directory, suffix, target in (("VideoFlash", ".flv", actual_video), ("AudioWAV", ".wav", actual_audio)):
        folder = repo / directory
        if not folder.is_dir():
            raise ValueError(f"Required dataset directory is missing: {directory}")
        for path in sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == suffix):
            stem, actor = _stem_actor(path)
            rel = path.relative_to(repo).as_posix()
            if actor not in selected:
                continue
            record = expected.get(rel)
            if record is None:
                unexpected_paths.append(rel)
                continue
            if record.get("actor_id") != actor or record.get("media_kind") != ("video" if target is actual_video else "audio"):
                raise ValueError(f"Inventory path metadata mismatch for {rel}")
            pointer = parse_pointer(path)
            expected_oid = record.get("lfs_object_sha256")
            expected_size = record.get("expected_or_actual_size_bytes")
            if not isinstance(expected_oid, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_oid):
                raise ValueError(f"Inventory has no valid LFS SHA-256 for {rel}")
            if pointer is not None:
                if pointer["sha256"] != expected_oid or pointer["size_bytes"] != expected_size:
                    raise ValueError(f"LFS pointer changed from the verified inventory: {rel}")
                materialized = False
            else:
                if not path.is_file() or path.stat().st_size != expected_size or _sha256(path) != expected_oid:
                    raise ValueError(f"Materialized file fails its verified size/SHA-256: {rel}")
                materialized = True
            if stem in target:
                raise ValueError(f"Duplicate selected filename stem in {directory}: {stem}")
            target[stem] = {"actor_id": actor, "path": path, "relative_path": rel,
                "sha256": expected_oid, "size_bytes": expected_size,
                "is_pointer": pointer is not None, "materialized": materialized}
    if unexpected_paths:
        raise ValueError(f"Unexpected or unselected media paths found: {unexpected_paths[:5]}")
    selected_expected = {path: row for path, row in expected.items() if row.get("actor_id") in selected}
    selected_actual_paths = {row["relative_path"] for row in actual_video.values()} | {row["relative_path"] for row in actual_audio.values()}
    if set(selected_expected) != selected_actual_paths:
        missing = sorted(set(selected_expected) - selected_actual_paths)
        raise ValueError(f"Selected actor pointer files are missing: {missing[:5]}")
    if set(actual_video) != set(actual_audio):
        raise ValueError("Selected VideoFlash and AudioWAV stems do not match exactly")
    if len(actual_video) != APPROVED_PAIR_COUNT:
        raise ValueError(f"Expected 2,617 exact selected stems, found {len(actual_video)}")
    actor_rows = {row["actor_id"]: row for row in plan["per_actor_cost_breakdown"]}
    actual_pair_counts: dict[str, int] = {}
    for stem in actual_video:
        actor = actual_video[stem]["actor_id"]
        if actual_audio[stem]["actor_id"] != actor:
            raise ValueError(f"Actor mismatch for exact matched stem {stem}")
        actual_pair_counts[actor] = actual_pair_counts.get(actor, 0) + 1
    for actor, row in actor_rows.items():
        if actual_pair_counts.get(actor, 0) != row["matched_sample_count"]:
            raise ValueError(f"Paired sample count changed for Actor ID {actor}")
    video_bytes = sum(row["size_bytes"] for row in actual_video.values())
    audio_bytes = sum(row["size_bytes"] for row in actual_audio.values())
    total = video_bytes + audio_bytes
    if (video_bytes, audio_bytes, total) != (APPROVED_VIDEO_BYTES, APPROVED_AUDIO_BYTES, APPROVED_TOTAL_BYTES):
        raise ValueError("Selected pointer byte totals differ from the approved plan")
    if total > APPROVED_BYTE_CAP:
        raise ValueError("Selected media exceeds the absolute 1,000,000,000-byte cap")
    objects: dict[str, dict] = {}
    for row in list(actual_video.values()) + list(actual_audio.values()):
        oid, size = row["sha256"], row["size_bytes"]
        if oid in objects and objects[oid]["size_bytes"] != size:
            raise ValueError(f"Repeated LFS object {oid} has inconsistent expected sizes")
        obj = objects.setdefault(oid, {"sha256": oid, "size_bytes": size, "paths": []})
        obj["paths"].append(row["relative_path"])
    return {"video_files": actual_video, "audio_files": actual_audio,
            "objects": objects, "video_bytes": video_bytes, "audio_bytes": audio_bytes,
            "total_bytes": total, "paired_sample_count": len(actual_video),
            "materialized_file_count": sum(not row["is_pointer"] for row in list(actual_video.values()) + list(actual_audio.values()))}


def _git_repo_info(repo: Path, *, run=subprocess.run) -> tuple[str, str]:
    git_dir = repo / ".git"
    if not git_dir.is_dir():
        raise ValueError("Dataset path is not a normal Git checkout")
    if shutil.which("git"):
        commit = run(["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
                     check=True, capture_output=True, text=True).stdout.strip()
        origin = run(["git", "-C", str(repo), "remote", "get-url", "origin"],
                     check=True, capture_output=True, text=True).stdout.strip()
    else:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:]
            ref_file = git_dir / ref
            if ref_file.is_file():
                commit = ref_file.read_text(encoding="ascii").strip()
            else:
                packed = git_dir / "packed-refs"
                matches = [line.split(" ", 1)[0] for line in packed.read_text(encoding="ascii").splitlines()
                           if line and not line.startswith("#") and not line.startswith("^") and line.endswith(" " + ref)]
                if len(matches) != 1:
                    raise ValueError("Cannot resolve checked-out commit from local Git metadata")
                commit = matches[0]
        else:
            commit = head
        config = configparser.ConfigParser()
        config.read(git_dir / "config", encoding="utf-8")
        origin = config.get('remote "origin"', "url", fallback="")
    if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
        raise ValueError("Cannot validate the current checked-out commit hash")
    if commit != APPROVED_COMMIT:
        raise ValueError(f"Checked-out commit differs from the approved inventory commit: {commit}")
    if origin.rstrip("/").lower() != APPROVED_ORIGIN.lower():
        raise ValueError(f"Unapproved Git remote origin: {origin!r}")
    return commit, origin


def _lfs_objects_dir(repo: Path, lfs_env_output: str | None = None) -> Path:
    if lfs_env_output:
        match = re.search(r"(?m)^LocalMediaDir=(.+?)\r?$", lfs_env_output)
        if match:
            return Path(match.group(1).strip())
    return repo / ".git" / "lfs" / "objects"


def _lfs_cache_snapshot(objects_dir: Path) -> tuple[dict[str, Path], int]:
    found: dict[str, Path] = {}
    total_bytes = 0
    if not objects_dir.exists():
        return found, total_bytes
    for path in objects_dir.rglob("*"):
        if path.is_file():
            total_bytes += path.stat().st_size
            if re.fullmatch(r"[0-9a-f]{64}", path.name):
                found[path.name] = path
    return found, total_bytes


def _lfs_object_path(objects_dir: Path, oid: str) -> Path:
    return objects_dir / oid[:2] / oid[2:4] / oid


def _verify_lfs_objects(objects_dir: Path, expected_objects: dict[str, dict]) -> dict:
    verified = []
    for oid, expected in sorted(expected_objects.items()):
        path = _lfs_object_path(objects_dir, oid)
        if not path.is_file():
            raise ValueError(f"Expected LFS object is missing from cache: {oid}")
        size = path.stat().st_size
        digest = _sha256(path)
        if size != expected["size_bytes"] or digest != oid:
            raise ValueError(f"LFS object failed size/SHA-256 verification: {oid}")
        verified.append({"sha256": oid, "size_bytes": size, "cache_path": str(path)})
    return {"verified_object_count": len(verified), "verified_objects": verified}


def _selected_patterns(actor_ids: list[str]) -> list[str]:
    patterns = []
    for actor in actor_ids:
        patterns.extend((f"VideoFlash/{actor}_*.flv", f"AudioWAV/{actor}_*.wav"))
    return patterns


def _checkout_paths(repo: Path, paths: list[str], *, run=subprocess.run) -> None:
    # Keep each Windows process command comfortably below the CreateProcess limit.
    batch: list[str] = []
    chars = 0
    for rel in paths:
        if batch and chars + len(rel) + 1 > 7000:
            run(["git", "-C", str(repo), "lfs", "checkout", *batch], check=True)
            batch, chars = [], 0
        batch.append(rel); chars += len(rel) + 1
    if batch:
        run(["git", "-C", str(repo), "lfs", "checkout", *batch], check=True)


def _verify_existing_selected_cache(objects_dir: Path, expected_objects: dict[str, dict]) -> dict[str, Path]:
    present = {}
    for oid, expected in expected_objects.items():
        path = _lfs_object_path(objects_dir, oid)
        if path.is_file():
            if path.stat().st_size != expected["size_bytes"] or _sha256(path) != oid:
                raise ValueError(f"Existing cached selected LFS object is corrupt: {oid}")
            present[oid] = path
    return present


def prepare_approved_download_dry_run(repo: Path, plan_path: Path, split_path: Path,
                                      inventory_path: Path, original_split_path: Path) -> dict:
    """Perform the complete local preflight and describe, but do not run, transfer."""
    plan, split, actor_ids = validate_approved_plan_files(plan_path, split_path, original_split_path)
    pointer_set = validate_selected_pointer_files(repo, plan, inventory_path)
    commit, origin = _git_repo_info(repo)
    objects_dir = _lfs_objects_dir(repo)
    cache_before, cache_bytes_before = _lfs_cache_snapshot(objects_dir)
    selected_cached = _verify_existing_selected_cache(objects_dir, pointer_set["objects"])
    uncached_objects = {oid: data for oid, data in pointer_set["objects"].items() if oid not in selected_cached}
    patterns = _selected_patterns(actor_ids)
    materialized = pointer_set["materialized_file_count"]
    selected_files = list(pointer_set["video_files"].values()) + list(pointer_set["audio_files"].values())
    command = (f'python backend/scripts/audit_cremad_pairing.py --repo "{repo.resolve()}" '
        f'--download-plan "{plan_path.resolve()}" --split-manifest "{split_path.resolve()}" '
        f'--execute-download')
    return {"status": "DRY_RUN_VALIDATED", "commit": commit, "remote_origin": origin,
        "selected_actor_ids": actor_ids, "selected_actor_count": len(actor_ids),
        "selected_file_count": len(selected_files), "selected_paired_sample_count": pointer_set["paired_sample_count"],
        "actor_ids_by_split": plan["actor_ids_by_split"],
        "video_bytes": pointer_set["video_bytes"], "audio_bytes": pointer_set["audio_bytes"],
        "expected_file_payload_bytes": pointer_set["total_bytes"],
        "absolute_budget_bytes": APPROVED_BYTE_CAP,
        "remaining_budget_bytes": APPROVED_BYTE_CAP - pointer_set["total_bytes"],
        "unique_lfs_object_count": len(pointer_set["objects"]),
        "unique_object_payload_bytes": sum(v["size_bytes"] for v in pointer_set["objects"].values()),
        "uncached_unique_object_count": len(uncached_objects),
        "expected_network_media_payload_bytes_if_executed": sum(v["size_bytes"] for v in uncached_objects.values()),
        "actual_wire_bytes": None,
        "lfs_cache_disk_bytes_before": cache_bytes_before,
        "selected_objects_already_cached": len(selected_cached),
        "working_tree_selected_media_bytes_current": sum(row["size_bytes"] for row in selected_files if row["materialized"]),
        "working_tree_selected_media_bytes_after_materialize": pointer_set["total_bytes"],
        "estimated_additional_disk_bytes_fetch_only": sum(v["size_bytes"] for v in uncached_objects.values()),
        "estimated_additional_disk_bytes_with_materialization": sum(v["size_bytes"] for v in uncached_objects.values()) +
            sum(max(0, row["size_bytes"] - row["path"].stat().st_size) for row in selected_files if row["is_pointer"]),
        "include_patterns": patterns, "excluded_repository_directories": ["AudioMP3", "all paths outside VideoFlash/ and AudioWAV/"],
        "no_git_lfs_transfer_performed": True, "execution_command": command,
        "materialize_command": command + " --materialize"}


def execute_approved_download(repo: Path, plan_path: Path, split_path: Path,
                              inventory_path: Path, original_split_path: Path,
                              *, materialize: bool, run=subprocess.run) -> dict:
    """Fetch only approved LFS paths. Caller must explicitly request execution."""
    plan, split, actor_ids = validate_approved_plan_files(plan_path, split_path, original_split_path)
    pointer_set = validate_selected_pointer_files(repo, plan, inventory_path)
    commit, origin = _git_repo_info(repo, run=run)
    # `git lfs` may work as a Git-for-Windows subcommand even if git-lfs.exe is
    # not separately on PATH. Version/env are local commands and transfer none.
    run(["git", "-C", str(repo), "lfs", "version"], check=True, capture_output=True, text=True)
    lfs_env = run(["git", "-C", str(repo), "lfs", "env"], check=True, capture_output=True, text=True).stdout
    objects_dir = _lfs_objects_dir(repo, lfs_env)
    cache_before, cache_bytes_before = _lfs_cache_snapshot(objects_dir)
    _verify_existing_selected_cache(objects_dir, pointer_set["objects"])
    uncached = {oid: obj for oid, obj in pointer_set["objects"].items() if oid not in cache_before}
    expected_network_payload = sum(obj["size_bytes"] for obj in uncached.values())
    include = ",".join(_selected_patterns(actor_ids))
    # Exact selected directories/extensions only; commit is pinned, no pull is used.
    run(["git", "-C", str(repo), "lfs", "fetch", "origin", commit,
         f"--include={include}", "--exclude="], check=True)
    object_verification = _verify_lfs_objects(objects_dir, pointer_set["objects"])
    cache_after_fetch, cache_bytes_after_fetch = _lfs_cache_snapshot(objects_dir)
    new_oids = set(cache_after_fetch) - set(cache_before)
    unexpected_new = sorted(new_oids - set(pointer_set["objects"]))
    if unexpected_new:
        raise ValueError(f"Unselected LFS objects were added during this fetch: {unexpected_new[:10]}")
    materialized = False
    if materialize:
        paths = sorted([r["relative_path"] for r in pointer_set["video_files"].values()] +
                       [r["relative_path"] for r in pointer_set["audio_files"].values()])
        _checkout_paths(repo, paths, run=run)
        post = validate_selected_pointer_files(repo, plan, inventory_path)
        if post["materialized_file_count"] != 2 * APPROVED_PAIR_COUNT:
            raise ValueError("Not all 5,234 selected media files were materialized")
        materialized = True
    else:
        post = validate_selected_pointer_files(repo, plan, inventory_path)
    cache_after, cache_bytes_after = _lfs_cache_snapshot(objects_dir)
    after_new_oids = set(cache_after) - set(cache_before)
    unexpected_new = sorted(after_new_oids - set(pointer_set["objects"]))
    if unexpected_new:
        raise ValueError(f"Unselected LFS objects appeared during fetch/checkout: {unexpected_new[:10]}")
    receipt = {"status": "DOWNLOAD_VERIFIED", "created_utc": datetime.now(timezone.utc).isoformat(),
        "commit": commit, "remote_origin": origin, "plan_path": str(plan_path), "split_manifest_path": str(split_path),
        "plan_sha256": _sha256(plan_path), "split_manifest_sha256": _sha256(split_path),
        "inventory_sha256": _sha256(inventory_path), "actor_ids": actor_ids,
        "actor_ids_by_split": plan["actor_ids_by_split"],
        "paired_sample_count": pointer_set["paired_sample_count"],
        "expected_file_payload_bytes": pointer_set["total_bytes"],
        "video_bytes": pointer_set["video_bytes"], "audio_bytes": pointer_set["audio_bytes"],
        "unique_lfs_object_count": len(pointer_set["objects"]),
        "unique_lfs_object_bytes": sum(obj["size_bytes"] for obj in pointer_set["objects"].values()),
        "expected_network_media_payload_bytes_uncached_before_fetch": expected_network_payload,
        "actual_wire_bytes_reported_by_git_lfs": None,
        "lfs_cache_disk_bytes_before": cache_bytes_before,
        "lfs_cache_disk_bytes_after_fetch": cache_bytes_after_fetch,
        "lfs_cache_disk_bytes_after": cache_bytes_after,
        "new_lfs_object_ids": sorted(after_new_oids),
        "unselected_new_lfs_object_ids": [],
        "working_tree_media_payload_bytes_after": sum(row["size_bytes"] for row in
            list(post["video_files"].values()) + list(post["audio_files"].values()) if row["materialized"]),
        "working_tree_pointer_stub_bytes_after": sum(row["path"].stat().st_size for row in
            list(post["video_files"].values()) + list(post["audio_files"].values()) if row["is_pointer"]),
        "working_tree_selected_file_disk_bytes_after": sum(row["path"].stat().st_size for row in
            list(post["video_files"].values()) + list(post["audio_files"].values())),
        "materialization_requested": materialize, "materialization_verified": materialized,
        "verified_object_count": object_verification["verified_object_count"],
        "verified_objects": object_verification["verified_objects"],
        "lfs_object_manifest": [{"sha256": oid, "size_bytes": data["size_bytes"], "paths": data["paths"]}
                                 for oid, data in sorted(pointer_set["objects"].items())],
        "all_object_hashes_and_sizes_verified": True,
        "all_selected_files_materialized": materialized if materialize else None,
        "total_within_absolute_budget": pointer_set["total_bytes"] <= APPROVED_BYTE_CAP,
        "download_resume_note": "Rerun the same exact plan command after interruption; Git LFS reuses verified cached objects.",
        "media_downloaded_by_this_run": bool(after_new_oids), "lfs_fetch_command_executed": True}
    receipt_dir = OUTPUT
    receipt_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt_path = receipt_dir / f"download_receipt_{timestamp}.json"
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite receipt: {receipt_path}")
    receipt["receipt_path"] = str(receipt_path)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--clone-metadata", action="store_true", help="Opt in to shallow clone Git metadata and LFS pointers only.")
    parser.add_argument("--download", action="store_true", help="Opt in to budget-checked LFS media fetch (never default).")
    parser.add_argument("--download-plan", type=Path, help="Use this exact approved plan for a dry-run or explicit download.")
    parser.add_argument("--split-manifest", type=Path, default=APPROVED_SPLIT_PATH,
                        help="Split manifest paired with --download-plan.")
    parser.add_argument("--inventory", type=Path, default=INVENTORY_PATH,
                        help="Preserved per-file pointer inventory used to detect changed/missing pointers.")
    parser.add_argument("--execute-download", action="store_true", help="Authorize the plan-based Git LFS transfer.")
    parser.add_argument("--materialize", action="store_true", help="After fetching, materialize only approved paths in the worktree.")
    parser.add_argument("--plan-only", action="store_true", help="Write a budgeted actor plan only; never call Git/Git LFS.")
    parser.add_argument("--max-gb", default=str(MAX_GB), help="Decimal GB cap (1 GB is exactly 1,000,000,000 bytes).")
    args = parser.parse_args()
    try:
        max_bytes = _decimal_budget_bytes(args.max_gb)
    except ValueError as exc:
        parser.error(str(exc))
    if args.plan_only and (args.clone_metadata or args.download):
        parser.error("--plan-only cannot be combined with --clone-metadata or --download")
    if args.download_plan:
        if args.clone_metadata or args.download or args.plan_only:
            parser.error("--download-plan cannot be combined with --clone-metadata, --download, or --plan-only")
        try:
            preflight = prepare_approved_download_dry_run(args.repo.resolve(), args.download_plan.resolve(),
                args.split_manifest.resolve(), args.inventory.resolve(), ORIGINAL_SPLIT_PATH)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(json.dumps({"status": "DOWNLOAD_PLAN_REJECTED", "reason": str(exc),
                "network_transfer_performed": False}, indent=2))
            return 2
        if not args.execute_download:
            preflight["dry_run_default"] = True
            print(json.dumps(preflight, indent=2))
            return 0
        if not shutil.which("git"):
            print(json.dumps({"status": "EXECUTION_BLOCKED", "reason": "Git is not installed or not on PATH.",
                "network_transfer_performed": False}, indent=2))
            return 2
        try:
            receipt = execute_approved_download(args.repo.resolve(), args.download_plan.resolve(),
                args.split_manifest.resolve(), args.inventory.resolve(), ORIGINAL_SPLIT_PATH,
                materialize=args.materialize)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(json.dumps({"status": "DOWNLOAD_FAILED_OR_UNVERIFIED", "reason": str(exc)}, indent=2))
            return 2
        print(json.dumps({k: v for k, v in receipt.items() if k != "verified_objects"}, indent=2))
        return 0
    if args.execute_download or args.materialize:
        parser.error("--execute-download and --materialize require --download-plan")
    if args.plan_only:
        try:
            plan, split_doc = build_plan_only(args.repo.resolve(), OUTPUT / "inventory.json",
                OUTPUT / "split_manifest.json", max_bytes)
            OUTPUT.mkdir(parents=True, exist_ok=True)
            plan_path = OUTPUT / "download_plan_1gb.json" if max_bytes == 1_000_000_000 else OUTPUT / f"download_plan_{args.max_gb.replace('.', 'p')}gb.json"
            split_path = OUTPUT / "split_manifest_1gb.json" if max_bytes == 1_000_000_000 else OUTPUT / f"split_manifest_{args.max_gb.replace('.', 'p')}gb.json"
            plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
            split_path.write_text(json.dumps(split_doc, indent=2), encoding="utf-8")
        except (OSError, ValueError, AssertionError) as exc:
            print(json.dumps({"status": "PLAN_BLOCKED", "reason": str(exc), "media_downloaded": False}, indent=2))
            return 2
        summary = {"status": plan["status"], "budget_bytes": max_bytes,
            "selected_actor_count": plan.get("selected_actor_count", 0),
            "selected_paired_sample_count": plan.get("selected_paired_sample_count", 0),
            "train_validation_test_actor_counts": plan.get("train_validation_test_actor_counts"),
            "video_bytes": plan.get("video_bytes"), "audio_bytes": plan.get("audio_bytes"),
            "total_bytes": plan.get("total_bytes"), "remaining_budget_bytes": plan.get("remaining_budget_bytes"),
            "selected_actor_ids": plan.get("selected_actor_ids", []),
            "constraints_satisfied": plan.get("constraints_satisfied", False),
            "budget_satisfied": plan.get("budget_satisfied", plan.get("total_bytes", 0) <= max_bytes),
            "media_downloaded": False,
            "plan_path": str(plan_path), "split_manifest_path": str(split_path)}
        print(json.dumps(summary, indent=2))
        return 0 if plan["status"] == "PLAN_AVAILABLE" and plan["constraints_satisfied"] else 2
    if args.clone_metadata:
        try:
            clone_metadata(args.repo.resolve())
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            print(json.dumps({"status": "BLOCKED_METADATA_CLONE", "reason": str(exc),
                "git_available": shutil.which("git") is not None,
                "git_lfs_available": shutil.which("git-lfs") is not None}, indent=2))
            return 2
    inventory, pairs, state = audit(args.repo.resolve(), budget_bytes=max_bytes)
    if args.download:
        if inventory["status"] != "AUDIT_COMPLETE_METADATA_ONLY":
            print(json.dumps({"status": "BLOCKED_DOWNLOAD", "reason": "Complete pointer inventory is required before downloading."}, indent=2))
            return 2
        try:
            fetch_subset(args.repo.resolve(), state["plan"], max_bytes)
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            print(json.dumps({"status": "BLOCKED_DOWNLOAD", "reason": str(exc), "download_performed": False}, indent=2))
            return 2
        inventory, pairs, state = audit(args.repo.resolve(), budget_bytes=max_bytes)
    write_outputs(args.repo, inventory, pairs, state)
    print(json.dumps({"status": inventory["status"], "repo": str(args.repo), "counts": inventory["counts"],
                      "download_performed": bool(args.download), "output": str(OUTPUT)}, indent=2))
    return 0 if inventory["status"] == "AUDIT_COMPLETE_METADATA_ONLY" else 2


if __name__ == "__main__":
    raise SystemExit(main())

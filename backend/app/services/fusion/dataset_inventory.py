"""Safe inventory helpers for identity-paired face/voice research manifests.

Identity matching is accepted only through an explicit, evidence-bearing
crosswalk. Identical labels or filenames across modalities are never matched
automatically.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "usable", "success"}


def summarize_manifest(rows: Iterable[Mapping], *, identity_field: str = "identity_id",
                       sample_field: str = "sample_id") -> dict:
    """Count labeled samples and usable samples by identity without inspecting media."""
    total: Counter[str] = Counter()
    usable: Counter[str] = Counter()
    seen: set[str] = set()
    sample_count = 0
    usable_count = 0
    missing_identity = 0
    missing_sample_id = 0
    unusable_reasons: Counter[str] = Counter()
    for row in rows:
        sample = str(row.get(sample_field, "")).strip()
        identity = str(row.get(identity_field, "")).strip()
        if not identity:
            missing_identity += 1
            continue
        if not sample:
            missing_sample_id += 1
            continue
        if sample in seen:
            raise ValueError(f"Duplicate sample identifier in manifest: {sample}")
        seen.add(sample)
        sample_count += 1
        total[identity] += 1
        success = row.get("extraction_status")
        has_success_status = success is None or str(success).strip().lower() in {"success", "ok", "usable"}
        usable_flag = row.get("usable")
        has_usable_flag = usable_flag is None or _truthy(usable_flag)
        not_duplicate = not str(row.get("duplicate_of", "")).strip()
        good = has_success_status and has_usable_flag and not_duplicate
        if good:
            usable[identity] += 1
            usable_count += 1
        else:
            reason = (str(row.get("failure_reason") or row.get("extraction_reason") or
                          row.get("extraction_status") or "marked_unusable").strip())
            unusable_reasons[reason] += 1
    return {
        "identity_count": len(total), "sample_count": sample_count,
        "usable_sample_count": usable_count,
        "unusable_sample_count": sample_count - usable_count,
        "missing_identity_rows": missing_identity,
        "missing_sample_id_rows": missing_sample_id,
        "per_identity": {
            identity: {"samples": total[identity], "usable_samples": usable.get(identity, 0)}
            for identity in sorted(total)
        },
        "usable_sample_count_distribution": dict(sorted(Counter(usable.values()).items())),
        "unusable_reasons": dict(sorted(unusable_reasons.items())),
    }


def audit_identity_pairing(face_rows: Iterable[Mapping], voice_rows: Iterable[Mapping], *,
                           crosswalk: Iterable[Mapping] | None = None,
                           face_identity_field: str = "identity_id",
                           voice_identity_field: str = "identity_id",
                           minimum_samples_per_modality: int = 5) -> dict:
    """Summarize paired-data readiness using only explicitly reviewed identities.

    `crosswalk` rows must contain `face_identity`, `voice_identity`,
    `canonical_identity`, and non-empty `evidence`. A sample-pair capacity is
    only counted for mapped identities and means possible same-identity
    combinations, not synchronized capture sessions.
    """
    faces = list(face_rows)
    voices = list(voice_rows)
    face_summary = summarize_manifest(faces, identity_field=face_identity_field)
    voice_summary = summarize_manifest(voices, identity_field=voice_identity_field)
    face_counts = {k: v["usable_samples"] for k, v in face_summary["per_identity"].items()}
    voice_counts = {k: v["usable_samples"] for k, v in voice_summary["per_identity"].items()}
    maps = list(crosswalk or [])
    if not maps:
        return {
            "status": "BLOCKED_NO_REVIEWED_IDENTITY_CROSSWALK",
            "face": face_summary, "voice": voice_summary,
            "identity_mapping_provided": False,
            "shared_verified_identity_count": 0,
            "eligible_identity_count_minimum_samples_each_modality": 0,
            "usable_same_identity_pair_capacity": 0,
            "same_session_pair_count": 0,
            "minimum_samples_per_modality": minimum_samples_per_modality,
            "reason": "No reviewed face-to-voice identity crosswalk was supplied; labels and filenames are not matched automatically.",
        }
    seen_face: set[str] = set()
    seen_voice: set[str] = set()
    seen_canonical: set[str] = set()
    shared = []
    pair_capacity = 0
    eligible = 0
    same_session_pairs = 0
    for row in maps:
        f_id = str(row.get("face_identity", "")).strip()
        v_id = str(row.get("voice_identity", "")).strip()
        canonical = str(row.get("canonical_identity", "")).strip()
        evidence = str(row.get("evidence", "")).strip()
        if not f_id or not v_id or not canonical or not evidence:
            raise ValueError("Each crosswalk row needs face_identity, voice_identity, canonical_identity, and evidence.")
        if f_id in seen_face or v_id in seen_voice or canonical in seen_canonical:
            raise ValueError("Identity crosswalk must map identities one-to-one; duplicate mapping found.")
        seen_face.add(f_id); seen_voice.add(v_id); seen_canonical.add(canonical)
        nf, nv = face_counts.get(f_id, 0), voice_counts.get(v_id, 0)
        if nf and nv:
            capacity = nf * nv
            pair_capacity += capacity
            is_eligible = nf >= minimum_samples_per_modality and nv >= minimum_samples_per_modality
            eligible += int(is_eligible)
            session_pairs = 0
            if is_eligible:
                # Only count synchronized pair IDs if both manifests explicitly provide them.
                face_sessions = {str(x.get("pair_id", "")).strip() for x in faces
                                 if str(x.get(face_identity_field, "")).strip() == f_id
                                 and str(x.get("pair_id", "")).strip()}
                voice_sessions = {str(x.get("pair_id", "")).strip() for x in voices
                                  if str(x.get(voice_identity_field, "")).strip() == v_id
                                  and str(x.get("pair_id", "")).strip()}
                session_pairs = len(face_sessions & voice_sessions)
                same_session_pairs += session_pairs
            shared.append({"canonical_identity": canonical, "face_identity": f_id,
                           "voice_identity": v_id, "face_usable_samples": nf,
                           "voice_usable_samples": nv, "usable_same_identity_pair_capacity": capacity,
                           "meets_four_references_plus_probe": is_eligible,
                           "explicit_same_session_pairs": session_pairs,
                           "evidence": evidence})
    return {
        "status": "READY_FOR_SPLIT_REVIEW" if eligible >= 3 else "INSUFFICIENT_SHARED_IDENTITIES",
        "face": face_summary, "voice": voice_summary,
        "identity_mapping_provided": True,
        "shared_verified_identity_count": len(shared),
        "eligible_identity_count_minimum_samples_each_modality": eligible,
        "usable_same_identity_pair_capacity": pair_capacity,
        "same_session_pair_count": same_session_pairs,
        "minimum_samples_per_modality": minimum_samples_per_modality,
        "shared_identities": shared,
        "reason": None if eligible >= 3 else "At least three crosswalk-verified identities with four references and one probe per modality are required before split construction.",
    }

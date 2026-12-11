"""Read-only dataset integrity, quality, and reviewable outlier audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .features import DEFAULT_PROFILE, extract_features

MODALITIES = ("face", "voice", "fingerprint")


def _robust_outlier_rows(rows):
    """Flag only review candidates; never modify or delete source samples."""
    if len(rows) < 4:
        return []
    matrix = np.stack([r[1] for r in rows])
    center = np.median(matrix, axis=0)
    mad = np.median(np.abs(matrix - center), axis=0)
    scale = 1.4826 * mad
    scale[scale < 1e-7] = 1.0
    distances = np.sqrt(np.mean(((matrix - center) / scale) ** 2, axis=1))
    med = float(np.median(distances))
    dispersion = float(np.median(np.abs(distances - med)))
    limit = med + 3.5 * max(1.4826 * dispersion, 0.05)
    return [{"sample_id": rows[i][0], "robust_distance": round(float(distances[i]), 4),
             "review_threshold": round(limit, 4), "auto_deleted": False}
            for i in range(len(rows)) if distances[i] > limit]


def audit_dataset(participants, samples, sample_root: Path, profile=DEFAULT_PROFILE):
    """Inspect files and recomputed vectors; return JSON-safe diagnostics only."""
    root = Path(sample_root).resolve()
    participant_ids = {str(p["user_id"]) for p in participants}
    counts = {uid: {m: 0 for m in MODALITIES} for uid in participant_ids}
    sessions = {}
    sample_reports = []
    hashes = {}
    vectors_by_group = {}
    errors = 0
    invalid_vectors = 0

    for row in samples:
        item = dict(row)
        sample_id, user_id, modality = str(item["sample_id"]), str(item["user_id"]), str(item["modality"])
        if user_id in counts and modality in MODALITIES:
            counts[user_id][modality] += 1
        session_id = str(item.get("session_id") or "")
        sessions.setdefault((user_id, session_id), set()).add(modality)
        path = Path(item["path"]).resolve()
        report = {"sample_id": sample_id, "user_id": user_id, "modality": modality,
                  "session_id": session_id, "status": "valid", "quality": {}, "warnings": []}
        if not path.is_relative_to(root):
            errors += 1
            report.update(status="invalid_path", warnings=["Stored file path is outside the configured sample directory."])
            sample_reports.append(report)
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            errors += 1
            report.update(status="missing_or_unreadable", warnings=[str(exc)])
            sample_reports.append(report)
            continue
        digest = hashlib.sha256(raw).hexdigest()
        hashes.setdefault(digest, []).append(sample_id)
        try:
            vector, quality = extract_features(modality, raw, profile)
            vector = np.asarray(vector, dtype=np.float32).ravel()
            if not vector.size or not np.isfinite(vector).all():
                invalid_vectors += 1
                raise ValueError("Extractor returned an empty or non-finite feature vector.")
            report["quality"] = quality
            report["feature_dimension"] = int(vector.size)
            report["warnings"] = list(quality.get("warnings", []))
            vectors_by_group.setdefault((user_id, modality), []).append((sample_id, vector))
        except Exception as exc:
            errors += 1
            report["status"] = "corrupt_or_invalid_features"
            report["warnings"] = list(report.get("warnings", [])) + [str(exc)]
        sample_reports.append(report)

    duplicates = [ids for ids in hashes.values() if len(ids) > 1]
    missing = [{"user_id": uid, "modalities": [m for m in MODALITIES if counts[uid][m] == 0]}
               for uid in sorted(counts) if any(counts[uid][m] == 0 for m in MODALITIES)]
    session_rows = []
    for (uid, session), modalities in sorted(sessions.items()):
        has_face, has_voice = "face" in modalities, "voice" in modalities
        if has_face != has_voice:
            session_rows.append({"user_id": uid, "session_id": session,
                                 "modalities": sorted(modalities),
                                 "warning": "Face/voice session is incomplete for feature-level fusion."})

    outliers = []
    for (uid, modality), group in sorted(vectors_by_group.items()):
        try:
            for candidate in _robust_outlier_rows(group):
                outliers.append({"user_id": uid, "modality": modality, **candidate})
        except ValueError:
            # Mixed feature dimensions are already exposed in sample-level results.
            continue
    return {
        "profile": profile,
        "read_only": True,
        "summary": {
            "participants": len(participant_ids), "samples_in_database": len(samples),
            "samples_with_extraction_errors": errors, "invalid_feature_vectors": invalid_vectors,
            "duplicate_content_groups": len(duplicates), "outlier_review_candidates": len(outliers),
        },
        "participant_sample_counts": [{"user_id": uid, **counts[uid]} for uid in sorted(counts)],
        "missing_modalities": missing,
        "duplicate_samples_sha256": duplicates,
        "session_consistency_warnings": session_rows,
        "outlier_review_candidates": outliers,
        "samples": sample_reports,
        "note": "Suspected duplicates and outliers are reported for human review only; no files, rows, or model artifacts are deleted.",
    }

import pytest

from app.services.fusion.dataset_inventory import audit_identity_pairing, summarize_manifest


def _rows(identity, prefix, n, *, pair_ids=None):
    return [
        {"sample_id": f"{prefix}-{i}", "identity_id": identity,
         "usable": "true", "extraction_status": "success",
         **({"pair_id": pair_ids[i]} if pair_ids else {})}
        for i in range(n)
    ]


def test_identical_labels_are_not_matched_without_explicit_crosswalk():
    face = _rows("same-looking-label", "f", 6)
    voice = _rows("same-looking-label", "v", 6)
    result = audit_identity_pairing(face, voice)
    assert result["status"] == "BLOCKED_NO_REVIEWED_IDENTITY_CROSSWALK"
    assert result["shared_verified_identity_count"] == 0
    assert result["usable_same_identity_pair_capacity"] == 0


def test_explicit_evidence_crosswalk_counts_usable_samples_and_capacity():
    face = _rows("lfw:Person", "f", 6)
    face[0]["usable"] = "false"
    voice = _rows("librispeech:123", "v", 5,
                  pair_ids=["session-a", "session-b", "session-c", "session-d", "session-e"])
    crosswalk = [{"face_identity": "lfw:Person", "voice_identity": "librispeech:123",
                  "canonical_identity": "person-001", "evidence": "reviewed consented identity crosswalk"}]
    result = audit_identity_pairing(face, voice, crosswalk=crosswalk)
    assert result["status"] == "INSUFFICIENT_SHARED_IDENTITIES"
    assert result["shared_verified_identity_count"] == 1
    assert result["eligible_identity_count_minimum_samples_each_modality"] == 1
    assert result["usable_same_identity_pair_capacity"] == 25
    assert result["shared_identities"][0]["face_usable_samples"] == 5
    assert result["shared_identities"][0]["meets_four_references_plus_probe"] is True
    assert result["same_session_pair_count"] == 0


def test_crosswalk_requires_evidence_and_one_to_one_identity_mapping():
    face = _rows("face-a", "f", 5)
    voice = _rows("voice-a", "v", 5)
    with pytest.raises(ValueError, match="evidence"):
        audit_identity_pairing(face, voice, crosswalk=[{
            "face_identity": "face-a", "voice_identity": "voice-a", "canonical_identity": "id-a"}])
    duplicate = [
        {"face_identity": "face-a", "voice_identity": "voice-a", "canonical_identity": "id-a", "evidence": "source 1"},
        {"face_identity": "face-a", "voice_identity": "voice-b", "canonical_identity": "id-b", "evidence": "source 2"},
    ]
    with pytest.raises(ValueError, match="one-to-one"):
        audit_identity_pairing(face, voice, crosswalk=duplicate)


def test_unusable_duplicate_and_missing_identity_rows_are_not_counted():
    rows = [
        {"sample_id": "ok", "identity_id": "A", "usable": "true", "extraction_status": "success"},
        {"sample_id": "bad", "identity_id": "A", "usable": "false", "failure_reason": "decode"},
        {"sample_id": "dup", "identity_id": "A", "usable": "true", "duplicate_of": "ok"},
        {"sample_id": "no-id", "identity_id": "", "usable": "true"},
    ]
    summary = summarize_manifest(rows)
    assert summary["identity_count"] == 1
    assert summary["sample_count"] == 3
    assert summary["usable_sample_count"] == 1
    assert summary["missing_identity_rows"] == 1

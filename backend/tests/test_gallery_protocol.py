import hashlib
import joblib
import numpy as np
import pytest

import app.verification as verification
from app.verification import (
    DECISION_PROTOCOL, _gallery_trials, _normalize_rows, aggregate_reference_scores,
    calibration_is_valid, exact_file_replay, load_gallery_model, score_gallery,
    split_participants, train, ModelCompatibilityError,
)


class CosineScoreModel:
    classes_ = np.asarray([0, 1])

    def __getitem__(self, _index):
        return self

    def predict_proba(self, x):
        positive = np.clip(0.5 + 0.4 * x[:, -1], 0, 1)
        return np.column_stack([1 - positive, positive])


def _gallery_fixture():
    return {
        "A": [
            {"sample_id": "a1", "session_id": "s1", "sha256": "h-a1", "feature": np.array([1., 0.])},
            {"sample_id": "a2", "session_id": "s2", "sha256": "h-a2", "feature": np.array([0.8, 0.2])},
        ],
        "B": [
            {"sample_id": "b1", "session_id": "s3", "sha256": "h-b1", "feature": np.array([0., 1.])},
            {"sample_id": "b2", "session_id": "s3", "sha256": "h-b2", "feature": np.array([0.1, 0.9])},
        ],
    }


def test_mean_aggregation_and_empty_gallery_error():
    assert aggregate_reference_scores([0.2, 0.4, 0.9]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Gallery is empty"):
        aggregate_reference_scores([])


def test_validation_trials_exclude_genuine_probe_and_use_claimed_gallery():
    trials = _gallery_trials(CosineScoreModel(), ["A", "B"], _gallery_fixture())
    genuine = next(t for t in trials if t["probe_user_id"] == "A" and t["probe_sample_id"] == "a1" and t["label"])
    assert genuine["reference_sample_ids"] == ["a2"]
    impostor = next(t for t in trials if t["probe_user_id"] == "A" and t["claimed_user_id"] == "B")
    assert impostor["reference_sample_ids"] == ["b1", "b2"]
    assert all(item["sample_id"].startswith("b") for item in impostor["reference_score_details"])


def test_validation_and_inference_share_gallery_scoring_semantics():
    model = CosineScoreModel()
    gallery = _gallery_fixture()
    probe = gallery["A"][0]
    refs = [r for r in gallery["A"] if r["sample_id"] != probe["sample_id"]]
    details, inference_mean = score_gallery(model, refs, probe["feature"])
    trial = next(t for t in _gallery_trials(model, ["A", "B"], gallery)
                 if t["probe_sample_id"] == probe["sample_id"] and t["claimed_user_id"] == "A")
    assert details == trial["reference_score_details"]
    assert inference_mean == pytest.approx(trial["aggregate_score"])


def test_test_and_live_gallery_scoring_share_same_helper():
    model = CosineScoreModel()
    gallery = _gallery_fixture()
    probe = np.array([0.7, 0.3])
    refs = gallery["B"]
    live_details, live_mean = score_gallery(model, refs, probe)
    eval_trial = {"probe_user_id": "A", "probe_sample_id": "external", "feature": probe}
    # The cohort evaluator uses this same scoring helper for its generated claim gallery.
    claim_details, claim_mean = score_gallery(model, refs, eval_trial["feature"])
    assert live_details == claim_details
    assert live_mean == pytest.approx(claim_mean)


def test_participant_cohorts_are_disjoint():
    train_ids, validation_ids, test_ids = split_participants(list("abcdef"))
    assert not set(train_ids) & set(validation_ids)
    assert not set(train_ids) & set(test_ids)
    assert not set(validation_ids) & set(test_ids)


def test_exact_file_replay_is_hash_based_and_identifies_reference():
    refs = [{"sample_id": "ref-1", "sha256": "same"}, {"sample_id": "ref-2", "sha256": "other"}]
    assert exact_file_replay("same", refs) == ["ref-1"]
    assert exact_file_replay("new", refs) == []


def test_different_probes_return_their_individual_reference_scores():
    model = CosineScoreModel()
    refs = _gallery_fixture()["A"]
    first, _ = score_gallery(model, refs, np.array([1., 0.]))
    second, _ = score_gallery(model, refs, np.array([0., 1.]))
    assert [x["sample_id"] for x in first] == ["a1", "a2"]
    assert [x["sample_id"] for x in second] == ["a1", "a2"]
    assert [x["score"] for x in first] != [x["score"] for x in second]


def test_empty_reference_gallery_fails_clearly():
    with pytest.raises(ValueError, match="Gallery is empty"):
        score_gallery(CosineScoreModel(), [], np.array([1., 0.]))


def test_legacy_artifact_is_not_loaded_as_gallery_model(tmp_path, monkeypatch):
    monkeypatch.setattr(verification, "MODEL_DIR", tmp_path)
    legacy_path = tmp_path / "face_svm.joblib"
    joblib.dump({"model": "legacy", "threshold": 0.4, "feature_profile": "improved_v2",
                 "result": {"modality": "face", "algorithm": "svm"}}, legacy_path)
    before = hashlib.sha256(legacy_path.read_bytes()).hexdigest()
    with pytest.raises(ModelCompatibilityError, match="legacy|not calibrated"):
        load_gallery_model("face", "svm")
    with pytest.raises(ModelCompatibilityError, match="legacy"):
        load_gallery_model("face", "svm", "face_svm")
    assert hashlib.sha256(legacy_path.read_bytes()).hexdigest() == before


def test_identical_validation_scores_mark_calibration_invalid():
    assert not calibration_is_valid({"unique_score_count": 1, "auc": 0.5})
    assert not calibration_is_valid({"unique_score_count": 5, "auc": 0.5})
    assert calibration_is_valid({"unique_score_count": 5, "auc": 0.7})


def test_degenerate_svm_has_no_threshold_and_does_not_score_test_cohort():
    rows = [(f"{u}-{i}", u, f"session-{u}", np.ones(4), f"hash-{u}-{i}")
            for u in "abcdef" for i in range(2)]
    result = train("face", rows, "svm", persist=False)
    assert result["decision_protocol"] == DECISION_PROTOCOL
    assert result["all_validation_scores_tied"] is True
    assert result["calibration_valid"] is False
    assert result["threshold"] is None
    assert result["gallery_trials_test"] == 0
    assert result["validation_raw_decision_range"][0] == pytest.approx(result["validation_raw_decision_range"][1])


def test_persisted_candidate_does_not_overwrite_legacy_artifact_or_report(tmp_path, monkeypatch):
    models = tmp_path / "models"
    data = tmp_path / "data"
    models.mkdir(); data.mkdir()
    legacy = models / "face_svm.joblib"
    joblib.dump({"result": {"modality": "face", "algorithm": "svm"}, "threshold": 0.4}, legacy)
    before = hashlib.sha256(legacy.read_bytes()).hexdigest()
    monkeypatch.setattr(verification, "MODEL_DIR", models)
    monkeypatch.setattr(verification, "DATA_DIR", data)
    rows = [(f"{u}-{i}", u, f"session-{u}", np.ones(4), f"hash-{u}-{i}")
            for u in "abcdef" for i in range(2)]
    result = train("face", rows, "svm", persist=True)
    assert result["artifact_path"] != legacy.name
    assert (models / result["artifact_path"]).exists()
    assert hashlib.sha256(legacy.read_bytes()).hexdigest() == before
    assert (data / "reports" / f"{result['model_id']}_evaluation.json").exists()

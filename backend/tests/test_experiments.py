import numpy as np
import pytest

from app.services.evaluation import ExperimentData, evaluate_hierarchical, run_verification_experiment
from app.services.training import ModelNotTrainedError, VerificationModel
from app.services.verification import InsufficientDataError
from tests.conftest import make_table


def _data(name="t", seed=0, **kw):
    users, sessions, X = make_table(seed=seed, **kw)
    return ExperimentData(name, "face", "synthetic-numeric", users, sessions, {"f": X}, {"face": ["f"]})


@pytest.mark.parametrize("clf", ["svm", "rf", "knn"])
def test_experiment_runs_and_reports_consistent_counts(clf, tmp_path):
    res, out = run_verification_experiment(_data(), clf, save_to=tmp_path / "m.joblib")
    assert res["status"] == "evaluated" and res["classifier"] == clf
    cm = res["test"]["confusion_matrix"]
    assert cm["tp"] + cm["fn"] == res["test_trials"]["n_genuine"] and cm["fp"] + cm["tn"] == res["test_trials"]["n_impostor"]
    assert res["test_trials"]["n_genuine"] == res["test_trials"]["n_impostor"]        # balanced by default
    assert res["dataset"]["rows_per_partition"] == {"train": 48, "val": 24, "test": 24}
    assert 0 <= res["test"]["far"] <= 1 and 0 <= res["test"]["frr"] <= 1 and 0 <= res["test"]["auc"] <= 1
    assert "frozen" in res["threshold_source"] and res["threshold"] == out.threshold
    assert VerificationModel.load(tmp_path / "m.joblib").threshold == out.threshold


def test_threshold_comes_from_validation_not_test():
    """Tampering with TEST scores' source rows must not move the frozen threshold."""
    d1 = _data(seed=3)
    r1, _ = run_verification_experiment(d1, "rf")
    d2 = _data(seed=3)
    test_rows = np.nonzero(d2.sessions == "s004")[0]
    d2.blocks["f"][test_rows] += 25.0                                             # wreck the test session only
    r2, _ = run_verification_experiment(d2, "rf")
    assert r1["threshold"] == r2["threshold"]                                    # chosen on val; identical
    assert r1["validation"]["eer"] == r2["validation"]["eer"]
    assert r1["test"]["far"] != r2["test"]["far"] or r1["test"]["frr"] != r2["test"]["frr"]


def test_scaler_statistics_ignore_val_and_test_rows():
    users, sessions, X = make_table(seed=5)
    parts_train = np.nonzero(np.isin(sessions, ["s001", "s002"]))[0]
    m1 = VerificationModel("rf", {"face": ["f"]})
    m1.fit({"f": X}, users, sessions, parts_train)
    X2 = X.copy(); X2[np.isin(sessions, ["s003", "s004"])] += 100
    m2 = VerificationModel("rf", {"face": ["f"]})
    m2.fit({"f": X2}, users, sessions, parts_train)
    assert np.allclose(m1.scaler.scalers["f"].mean_, m2.scaler.scalers["f"].mean_)


def test_well_separated_synthetic_clusters_are_learnable_sanity_check():
    res, _ = run_verification_experiment(_data(spread=0.3), "svm")
    assert res["test"]["auc"] > 0.9        # plumbing sanity ONLY - says nothing about real biometric accuracy


def test_insufficient_sessions_is_a_clear_error():
    with pytest.raises(InsufficientDataError, match="at least 3"):
        run_verification_experiment(_data(n_sessions=2), "svm")


def test_single_user_is_insufficient():
    with pytest.raises(InsufficientDataError):
        run_verification_experiment(_data(n_users=1), "svm")


def test_small_dataset_emits_honest_warnings():
    res, _ = run_verification_experiment(_data(n_users=3), "rf")
    assert any("identities" in w for w in res["warnings"])


def test_early_fusion_experiment_uses_single_concatenated_space():
    users, sessions, Xf = make_table(seed=1, dim=30)
    _, _, Xv = make_table(seed=2, dim=8)
    d = ExperimentData("fusion", "fusion", "face+voice", users, sessions, {"face": Xf, "voice": Xv}, {"face": ["face"], "voice": ["voice"]})
    res, out = run_verification_experiment(d, "svm")
    assert out.model.meta["pair_feature_dim"] == 2 * (30 + 8) + 3                 # one classifier over the fused vector
    assert res["status"] == "evaluated"


def test_hierarchical_and_policy_properties():
    users, sessions, Xf = make_table(seed=1, spread=0.9)
    _, _, Xv = make_table(seed=2, dim=8, spread=0.9)
    face = ExperimentData("face", "face", "f", users, sessions, {"f": Xf}, {"face": ["f"]})
    voice = ExperimentData("voice", "voice", "v", users, sessions, {"v": Xv}, {"voice": ["v"]})
    rf, of = run_verification_experiment(face, "rf")
    rv, ov = run_verification_experiment(voice, "rf")
    h = evaluate_hierarchical("face->voice", [("face", of), ("voice", ov)])
    assert h["test"]["far"] <= min(rf["test"]["far"], rv["test"]["far"]) + 1e-12   # AND can only reduce false accepts
    assert h["test"]["frr"] >= max(rf["test"]["frr"], rv["test"]["frr"]) - 1e-12   # ...and only increase false rejects
    rej = h["test"]["rejected_at_stage"]
    total_rej = sum(v["genuine_rejected"] + v["impostor_rejected"] for v in rej.values())
    cm = h["test"]["confusion_matrix"]
    assert total_rej == cm["fn"] + cm["tn"]


def test_hierarchical_rejects_misaligned_trials():
    face = _data("a", seed=0)
    voice = _data("b", seed=1, n_users=3)
    _, oa = run_verification_experiment(face, "rf")
    _, ob = run_verification_experiment(voice, "rf")
    with pytest.raises(ValueError, match="same trials"):
        evaluate_hierarchical("bad", [("a", oa), ("b", ob)])


def test_untrained_model_never_accepts(tmp_path):
    with pytest.raises(ModelNotTrainedError):
        VerificationModel.load(tmp_path / "missing.joblib")
    m = VerificationModel("svm", {"face": ["f"]})
    with pytest.raises(ModelNotTrainedError):
        m.pair_proba(np.zeros((1, 3)), np.zeros((1, 3)))
    with pytest.raises(ModelNotTrainedError):
        m.decide(0.99)

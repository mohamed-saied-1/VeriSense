import numpy as np
import pytest

from app.services.evaluation import (MetricError, compute_eer, confusion_counts, far_frr_curve, roc_data, verification_metrics,
                                     wilson_interval)


def test_label_convention_and_confusion():
    labels = [1, 1, 1, 1, 0, 0, 0, 0]          # 1 = genuine (positive)
    scores = [.9, .8, .4, .2, .6, .3, .2, .1]
    c = confusion_counts(labels, np.array(scores) >= 0.5)
    assert c == {"tp": 2, "fn": 2, "fp": 1, "tn": 3}


def test_far_frr_formulas_hand_computed():
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    scores = [.9, .8, .4, .2, .6, .3, .2, .1]
    m = verification_metrics(labels, scores, 0.5)
    assert m["far"] == pytest.approx(1 / 4)    # FP / (FP + TN)
    assert m["frr"] == pytest.approx(2 / 4)    # FN / (FN + TP)
    assert m["accuracy"] == pytest.approx(5 / 8)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(1 / 2)
    assert m["f1"] == pytest.approx(2 * (2 / 3) * (1 / 2) / (2 / 3 + 1 / 2))
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 0.75) / 2)


def test_threshold_is_inclusive_accept_when_score_ge_threshold():
    m = verification_metrics([1, 0], [0.5, 0.5], 0.5)
    assert m["confusion_matrix"] == {"tp": 1, "fn": 0, "fp": 1, "tn": 0}


def test_eer_perfect_separation_is_zero():
    eer, thr = compute_eer([1, 1, 1, 0, 0, 0], [.9, .8, .7, .3, .2, .1])
    assert eer == 0.0 and 0.3 < thr <= 0.7


def test_eer_known_overlap():
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    scores = [.9, .8, .6, .4, .7, .5, .3, .1]
    eer, thr = compute_eer(labels, scores)
    _, far, frr = far_frr_curve(labels, scores)
    assert eer == pytest.approx(0.25)
    assert np.min(np.abs(far - frr)) == pytest.approx(0.0, abs=0.26)


def test_eer_random_scores_near_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000); s = rng.random(4000)
    assert compute_eer(y, s)[0] == pytest.approx(0.5, abs=0.05)


def test_roc_auc_bounds_and_perfect():
    r = roc_data([1, 1, 0, 0], [.9, .8, .2, .1])
    assert r["auc"] == 1.0 and r["fpr"][0] == 0 and r["tpr"][-1] == 1 and all(np.isfinite(r["thresholds"]))


def test_single_class_raises():
    with pytest.raises(MetricError):
        verification_metrics([1, 1, 1], [.1, .2, .3], 0.5)
    with pytest.raises(MetricError):
        compute_eer([0, 0], [.1, .2])


def test_wilson_interval_sanity():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2           # 0 errors in 20 trials is NOT "0 % true error rate"
    assert wilson_interval(0, 0) is None

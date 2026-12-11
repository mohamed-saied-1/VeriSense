import numpy as np
import pytest

from app.services.command_recognition import CommandModelError, recognize, train_command_model


class _Stub:
    classes_ = np.array(["DASHBOARD", "HELP", "LOCK", "REPORTS"])

    def __init__(self, p):
        self.p = np.array([p])

    def predict_proba(self, X):
        return self.p


def test_low_confidence_utterance_is_unknown_not_forced_to_a_command():
    r = recognize(_Stub([0.30, 0.28, 0.22, 0.20]), np.zeros(96))
    assert r["command"] == "UNKNOWN" and r["best_guess"] == "DASHBOARD"
    assert recognize(_Stub([0.05, 0.05, 0.05, 0.85]), np.zeros(96))["command"] == "REPORTS"


def test_training_requires_enough_recordings_per_command():
    X = np.random.default_rng(0).normal(size=(5, 96))
    with pytest.raises(CommandModelError, match="at least 3"):
        train_command_model(X, np.array(["HELP", "HELP", "HELP", "LOCK", "LOCK"]))
    with pytest.raises(CommandModelError, match="two different"):
        train_command_model(X, np.array(["HELP"] * 5))

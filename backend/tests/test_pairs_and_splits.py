import numpy as np
import pytest

from app.services.verification import (InsufficientDataError, LeakageError, assert_no_leakage, build_training_pairs,
                                       build_trials, pair_features, select_references, split_by_session)
from tests.conftest import make_table


def test_split_is_session_aware_chronological(table):
    users, sessions, X = table
    parts, dropped = split_by_session(users, sessions)
    assert not dropped
    for name, expected in (("train", {"s001", "s002"}), ("val", {"s003"}), ("test", {"s004"})):
        assert set(sessions[parts[name]]) == expected
    assert_no_leakage(parts, users, sessions, X)
    assert sum(len(v) for v in parts.values()) == len(users)


def test_split_needs_three_sessions():
    users, sessions, _ = make_table(n_sessions=2)
    with pytest.raises(InsufficientDataError, match="at least 3"):
        split_by_session(users, sessions)


def test_split_can_drop_short_users_when_asked():
    u1, s1, _ = make_table(n_users=3, n_sessions=4)
    u2, s2, _ = make_table(n_users=1, n_sessions=2, prefix="short")
    parts, dropped = split_by_session(np.concatenate([u1, u2]), np.concatenate([s1, s2]), on_insufficient="drop")
    assert dropped == ["short0"]


def test_leakage_detector_catches_shared_row_session_and_duplicate_vector(table):
    users, sessions, X = table
    parts, _ = split_by_session(users, sessions)
    bad = {"train": parts["train"], "val": np.append(parts["val"], parts["train"][0]), "test": parts["test"]}
    with pytest.raises(LeakageError, match="appears in both"):
        assert_no_leakage(bad, users, sessions)
    mixed = {"train": np.append(parts["train"], parts["test"][0]), "val": parts["val"], "test": parts["test"][1:]}
    with pytest.raises(LeakageError, match="session"):
        assert_no_leakage(mixed, users, sessions)
    X2 = X.copy(); X2[parts["test"][0]] = X2[parts["train"][0]]       # same recording uploaded in two sessions
    with pytest.raises(LeakageError, match="duplicate"):
        assert_no_leakage(parts, users, sessions, X2)


def test_training_pairs_labels_balance_and_uniqueness(table):
    users, sessions, _ = table
    parts, _ = split_by_session(users, sessions)
    ps = build_training_pairs(users, sessions, parts["train"], np.random.default_rng(0))
    same = users[ps.a] == users[ps.b]
    assert np.array_equal(same, ps.labels.astype(bool))                 # genuine <=> same identity
    assert not np.any(ps.a == ps.b)
    assert len({(min(a, b), max(a, b)) for a, b in zip(ps.a, ps.b)}) == len(ps.a)
    assert ps.stats["n_genuine"] == ps.stats["n_impostor"]
    assert set(ps.a) | set(ps.b) <= set(parts["train"])                  # only training rows
    gen = ps.labels == 1
    assert np.all(sessions[ps.a[gen]] != sessions[ps.b[gen]]) and ps.stats["genuine_cross_session_fraction"] == 1.0


def test_pair_generation_needs_two_users():
    users, sessions, _ = make_table(n_users=1)
    parts, _ = split_by_session(users, sessions)
    with pytest.raises(InsufficientDataError):
        build_training_pairs(users, sessions, parts["train"], np.random.default_rng(0))


def test_trials_labels_balanced_and_references_from_train_only(table):
    users, sessions, _ = table
    parts, _ = split_by_session(users, sessions)
    rng = np.random.default_rng(1)
    refs = select_references(users, sessions, parts["train"], 4, rng)
    assert all(set(r) <= set(parts["train"]) and len(r) == 4 for r in refs.values())
    assert all(set(users[r]) == {u} for u, r in refs.items())
    assert all(len(set(sessions[r])) == 2 for r in refs.values())        # drawn across both training sessions
    t = build_trials(users, parts["test"], refs, rng)
    assert np.array_equal(users[t.probe] == t.claimed, t.labels.astype(bool))
    assert t.stats["n_genuine"] == t.stats["n_impostor"] == len(parts["test"])
    full = build_trials(users, parts["test"], refs, np.random.default_rng(1), impostor_claims_per_probe=None)
    assert full.stats["n_impostor"] == 3 * full.stats["n_genuine"]


def test_pair_features_shape_and_symmetry():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(5, 7)), rng.normal(size=(5, 7))
    F = pair_features(A, B)
    assert F.shape == (5, 2 * 7 + 3) and np.allclose(F, pair_features(B, A))
    assert np.allclose(pair_features(A, A)[:, 14], 1.0) and np.allclose(pair_features(A, A)[:, 15], 0.0)   # cos=1, dist=0

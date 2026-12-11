import numpy as np

from app.services.fingerprint import match_minutiae


def _random_minutiae(rng, n=30):
    return np.column_stack([rng.uniform(30, 220, n), rng.uniform(30, 220, n), rng.uniform(0, np.pi, n),
                            rng.choice([1.0, 3.0], n), rng.uniform(0.5, 1, n)]).astype(np.float32)


def _transform(m, deg, shift):
    d = np.deg2rad(deg); c, s = np.cos(d), np.sin(d)
    out = m.copy()
    out[:, 0] = c * m[:, 0] - s * m[:, 1] + shift[0]
    out[:, 1] = s * m[:, 0] + c * m[:, 1] + shift[1]
    out[:, 2] = np.mod(m[:, 2] + d, np.pi)
    return out


def test_matcher_recovers_known_rotation_and_translation():
    rng = np.random.default_rng(0)
    a = _random_minutiae(rng)
    for deg, shift in [(0, (0, 0)), (15, (12, -9)), (-25, (-20, 14)), (40, (5, 30))]:
        r = match_minutiae(a, _transform(a, deg, shift))
        assert r.matched >= 28, (deg, r)                       # nearly every minutia found despite pose change
        assert abs(r.rotation_deg - deg) < 2.5 or abs(abs(r.rotation_deg - deg) - 180) < 2.5


def test_matcher_scores_unrelated_sets_far_lower():
    rng = np.random.default_rng(1)
    a = _random_minutiae(rng)
    same = match_minutiae(a, _transform(a, 10, (5, 5))).score
    diff = [match_minutiae(a, _random_minutiae(np.random.default_rng(100 + k))).score for k in range(5)]
    assert same > 0.8 and max(diff) < 0.35


def test_matcher_handles_tiny_sets():
    r = match_minutiae(np.zeros((2, 5), np.float32), np.zeros((5, 5), np.float32))
    assert r.matched == 0 and r.score == 0.0

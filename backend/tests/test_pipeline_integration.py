"""Real extractors end to end on SYNTHETIC signals. Verifies plumbing (shapes, aux path, alignment), NOT biometric accuracy."""
import numpy as np

from app.services.evaluation import ExperimentData, run_verification_experiment
from app.services.fingerprint import extract_fingerprint_features, extract_minutiae, preprocess_fingerprint
from app.services.fusion import align_modalities
from app.services.voice import extract_voice_features, preprocess_audio
from tests.synthetic import synthetic_fingerprint


def _voice(f0, seed, sr=16000):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1.4, int(1.4 * sr), endpoint=False)
    s = sum(a * np.sin(2 * np.pi * f0 * k * t) for k, a in ((1, 0.5), (2, 0.25), (3, 0.12))) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    pad = lambda n: 0.004 * rng.standard_normal(int(n * sr))
    y, q = preprocess_audio(np.concatenate([pad(0.4), s, pad(0.4)]).astype("float32"), sr)
    assert q.ok
    return extract_voice_features(y)


def test_voice_experiment_with_real_extractor():
    users, sessions, X = [], [], []
    for u, f0 in enumerate([110, 150, 190]):
        for s in range(3):
            for k in range(4):
                users.append(f"u{u}"); sessions.append(f"s{s + 1:03d}"); X.append(_voice(f0 * (1 + 0.01 * s), 100 * u + 10 * s + k))
    d = ExperimentData("voice", "voice", "MFCC+ZCR+RMS", np.array(users), np.array(sessions), {"voice": np.array(X)}, {"voice": ["voice"]})
    res, _ = run_verification_experiment(d, "svm")
    assert res["status"] == "evaluated" and res["dataset"]["n_users"] == 3


def test_fingerprint_experiment_exercises_minutiae_pair_features():
    users, sessions, X, aux = [], [], [], []
    for u in range(3):
        for s in range(3):
            for k in range(3):
                img = synthetic_fingerprint(u + 1, angle_deg=4 * (k - 1) + 3 * s, shift=(3 * k, -2 * s), seed=u * 100 + s * 10 + k)
                st = preprocess_fingerprint(img)
                m = extract_minutiae(st)
                users.append(f"u{u}"); sessions.append(f"s{s + 1:03d}"); X.append(extract_fingerprint_features(st, m)); aux.append(m)
    d = ExperimentData("fp", "fingerprint", "ridge+minutiae", np.array(users), np.array(sessions), {"fp": np.array(X)}, {"fp": ["fp"]},
                       aux=aux, use_minutiae=True)
    res, out = run_verification_experiment(d, "rf")
    assert res["status"] == "evaluated"
    assert out.model.meta["pair_feature_dim"] == 2 * 47 + 3 + 4          # descriptor pair features + 4 minutiae-match features


def test_alignment_feeds_fusion_with_matching_rows():
    users = np.array(["a", "a", "b", "b"]); sessions = np.array(["s1", "s1", "s1", "s1"])
    al = align_modalities({"face": {"users": users, "sessions": sessions}, "voice": {"users": users[::-1], "sessions": sessions}})
    assert len(al.users) == 4 and not al.skipped

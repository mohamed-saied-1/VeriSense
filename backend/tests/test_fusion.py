import numpy as np
import pytest

from app.services.fusion import BlockScaler, MissingModalityError, align_modalities


def test_block_scaler_fits_on_train_only_and_balances_groups():
    rng = np.random.default_rng(0)
    train = {"hog": rng.normal(5, 2, (200, 30)), "lbp": rng.normal(1, 0.1, (200, 10)), "voice": rng.normal(-3, 4, (200, 6))}
    test = {k: v + 10 for k, v in train.items()}
    sc = BlockScaler({"face": ["hog", "lbp"], "voice": ["voice"]}).fit(train)
    mean_before = sc.scalers["hog"].mean_.copy()
    Z, Zt = sc.transform(train), sc.transform(test)
    assert np.allclose(sc.scalers["hog"].mean_, mean_before)               # transform never refits
    assert np.abs(Z.mean(0)).max() < 1e-9 and Zt.mean() > 0.1               # test is NOT centred by its own stats
    face_var, voice_var = Z[:, :40].var(0).sum(), Z[:, 40:].var(0).sum()
    assert face_var == pytest.approx(1.0, rel=1e-6) and voice_var == pytest.approx(1.0, rel=1e-6)


def test_early_fusion_is_single_concatenated_vector():
    rng = np.random.default_rng(0)
    blocks = {"hog": rng.normal(size=(10, 1764)), "lbp": rng.normal(size=(10, 640)), "voice": rng.normal(size=(10, 44))}
    Z = BlockScaler({"face": ["hog", "lbp"], "voice": ["voice"]}).fit(blocks).transform(blocks)
    assert Z.shape == (10, 1764 + 640 + 44)


def test_missing_block_raises():
    sc = BlockScaler({"face": ["hog"], "voice": ["voice"]}).fit({"hog": np.zeros((3, 2)), "voice": np.zeros((3, 2))})
    with pytest.raises(MissingModalityError):
        sc.transform({"hog": np.zeros((3, 2))})


def test_align_pairs_same_person_same_session_and_skips_missing():
    face = {"users": np.array(["a", "a", "a", "b", "b", "c"]), "sessions": np.array(["s1", "s1", "s2", "s1", "s2", "s1"])}
    voice = {"users": np.array(["a", "a", "b", "b", "d"]), "sessions": np.array(["s1", "s1", "s1", "s2", "s1"])}
    al = align_modalities({"face": face, "voice": voice})
    for r in range(len(al.users)):
        assert face["users"][al.index["face"][r]] == voice["users"][al.index["voice"][r]] == al.users[r]
        assert face["sessions"][al.index["face"][r]] == voice["sessions"][al.index["voice"][r]] == al.sessions[r]
    assert sorted(zip(al.users, al.sessions)) == [("a", "s1"), ("a", "s1"), ("b", "s1"), ("b", "s2")]
    skipped = {(s["user"], s["session"]): s["missing"] for s in al.skipped}
    assert skipped[("a", "s2")] == ["voice"] and skipped[("c", "s1")] == ["voice"] and skipped[("d", "s1")] == ["face"]

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_lfw_final_optimization import (  # noqa: E402
    fit_precomputed_svc,
    make_training_matrix,
    score_model_pairs,
    training_identity_feature_indices,
)


def test_training_pca_indices_exclude_validation_and_test():
    rows = [
        {"identity_id": "train_a", "usable": "true"},
        {"identity_id": "valid", "usable": "true"},
        {"identity_id": "train_b", "usable": "false"},
        {"identity_id": "test", "usable": "true"},
    ]
    assert training_identity_feature_indices(rows, {"train_a", "train_b"}) == [0]


def test_pair_matrix_dimensions_and_labels_for_saved_pair_rows():
    rng = np.random.default_rng(18)
    cache = rng.random((4, 8110), dtype=np.float32)
    ids = {f"id{i}": i for i in range(4)}
    rows = [
        {"sample_a": "id0", "sample_b": "id1", "label": "1"},
        {"sample_a": "id2", "sample_b": "id3", "label": "0"},
    ]
    manifest = []
    hog, labels = make_training_matrix(cache, manifest, ids, rows, "hog")
    combined, _ = make_training_matrix(cache, manifest, ids, rows, "combined")
    normalized, _ = make_training_matrix(cache, manifest, ids, rows, "hog_l2_normalized")
    assert hog.shape == (2, 16201)
    assert combined.shape == (2, 16221)
    assert normalized.shape == (2, 16201)
    assert labels.tolist() == [1, 0]
    assert np.isfinite(combined).all()


def test_pca_pair_features_are_projected_before_pair_construction():
    rng = np.random.default_rng(19)
    cache = rng.random((4, 8110), dtype=np.float32)
    ids = {f"id{i}": i for i in range(4)}
    rows = [
        {"sample_a": "id0", "sample_b": "id1", "label": "1"},
        {"sample_a": "id2", "sample_b": "id3", "label": "0"},
    ]
    train_descriptors = cache[[0, 1], :8100]
    pca = PCA(n_components=2, random_state=42).fit(train_descriptors)
    pca_lbp, labels = make_training_matrix(cache, [], ids, rows, "pca_2_lbp", pca, {})
    assert pca_lbp.shape == (2, 25)  # 2 * (2 PCA + 10 LBP) + cosine
    assert labels.tolist() == [1, 0]
    assert np.isfinite(pca_lbp).all()


def test_precomputed_rbf_adapter_matches_standard_svc_and_reloads(tmp_path):
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(64, 23)).astype(np.float32)
    y = np.asarray([0, 1] * 32, dtype=np.int8)
    probes = rng.normal(size=(13, 23)).astype(np.float32)
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    artifact_model = fit_precomputed_svc(x, y, scaler, scaled, 1.0, "scale", {})
    reference = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
            probability=False, random_state=42),
    ).fit(x, y)
    expected = 1 / (1 + np.exp(-reference.decision_function(probes)))
    actual = score_model_pairs(artifact_model, probes)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)

    path = tmp_path / "research-candidate.joblib"
    joblib.dump({"model": artifact_model, "decision_protocol": "gallery_mean_v1"}, path)
    loaded = joblib.load(path)
    assert loaded["decision_protocol"] == "gallery_mean_v1"
    np.testing.assert_array_equal(score_model_pairs(loaded["model"], probes), actual)

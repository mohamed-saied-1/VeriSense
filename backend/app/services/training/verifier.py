"""Pairwise biometric verifier: BlockScaler (train-only) -> pair features -> SVM / Random Forest / KNN -> P(genuine)."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from ..fingerprint import match_minutiae
from ..fusion import BlockScaler
from ..verification import build_training_pairs, pair_features

CLASSIFIERS = ("svm", "rf", "knn")
MODEL_FORMAT_VERSION = 1


class ModelNotTrainedError(RuntimeError):
    pass


def default_params(kind: str, seed: int) -> dict:
    return {
        "svm": dict(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
        "rf": dict(n_estimators=300, max_features="sqrt", min_samples_leaf=1, class_weight="balanced_subsample",
                   n_jobs=-1, random_state=seed),
        "knn": dict(n_neighbors=7, weights="distance", metric="euclidean"),
    }[kind]


def make_classifier(kind: str, params: dict):
    if kind == "svm":   # Platt (sigmoid) calibration -> P(genuine); single SVC fitted on all pairs
        return CalibratedClassifierCV(SVC(**params), method="sigmoid", cv=3, ensemble=False)
    if kind == "rf":
        return RandomForestClassifier(**params)
    if kind == "knn":
        return KNeighborsClassifier(**params)
    raise ValueError(f"classifier must be one of {CLASSIFIERS}")


def minutiae_match_features(aux_a, aux_b) -> np.ndarray:
    out = []
    for a, b in zip(aux_a, aux_b):
        m = match_minutiae(a, b)
        out.append([m.matched / 60.0, m.ratio, m.score, abs(m.rotation_deg) / 60.0])
    return np.array(out, dtype=np.float64)


class VerificationModel:
    def __init__(self, classifier: str, groups: dict[str, list[str]], use_minutiae: bool = False, seed: int = 42,
                 params: dict | None = None):
        if classifier not in CLASSIFIERS:
            raise ValueError(f"classifier must be one of {CLASSIFIERS}")
        self.kind, self.groups, self.use_minutiae, self.seed = classifier, groups, use_minutiae, seed
        self.params = params or default_params(classifier, seed)
        self.scaler = BlockScaler(groups)
        self.clf = None
        self.threshold: float | None = None
        self.meta: dict = {}

    # ---- training -------------------------------------------------------
    def fit(self, blocks: dict[str, np.ndarray], users, sessions, train_idx, aux=None,
            max_genuine: int | None = 2000, neg_ratio: float = 1.0) -> dict:
        """Scaler statistics AND pairs come exclusively from `train_idx` rows."""
        train_idx = np.asarray(train_idx)
        self.scaler.fit({k: v[train_idx] for k, v in blocks.items() if k in self.scaler.blocks})
        Xs = self.transform(blocks)
        pairs = build_training_pairs(users, sessions, train_idx, np.random.default_rng(self.seed + 1), max_genuine, neg_ratio)
        F = self._pair_feats(Xs[pairs.a], Xs[pairs.b], None if aux is None else [aux[i] for i in pairs.a],
                             None if aux is None else [aux[i] for i in pairs.b])
        self.clf = make_classifier(self.kind, self.params)
        self.clf.fit(F, pairs.labels)
        self.meta = {"pair_feature_dim": int(F.shape[1]), "training_pairs": pairs.stats}
        return pairs.stats

    # ---- inference ------------------------------------------------------
    def transform(self, blocks: dict[str, np.ndarray]) -> np.ndarray:
        return self.scaler.transform({k: v for k, v in blocks.items() if k in self.scaler.blocks})

    def _pair_feats(self, A, B, aux_a, aux_b) -> np.ndarray:
        F = pair_features(A, B)
        if self.use_minutiae:
            if aux_a is None or aux_b is None:
                raise ValueError("fingerprint verification needs minutiae sets for both samples")
            F = np.hstack([F, minutiae_match_features(aux_a, aux_b)])
        return F

    def pair_proba(self, Xa, Xb, aux_a=None, aux_b=None) -> np.ndarray:
        if self.clf is None:
            raise ModelNotTrainedError("model has not been trained")
        return self.clf.predict_proba(self._pair_feats(Xa, Xb, aux_a, aux_b))[:, list(self.clf.classes_).index(1)]

    def score_trials(self, Xs: np.ndarray, probe, claimed, refs: dict[str, np.ndarray], aux=None) -> np.ndarray:
        """Trial score = mean P(genuine) of the probe against every enrolment reference of the claimed identity."""
        a, b, owner = [], [], []
        for t, (p, u) in enumerate(zip(probe, claimed)):
            r = refs[str(u)]
            a.extend([int(p)] * len(r)); b.extend(int(x) for x in r); owner.extend([t] * len(r))
        a, b, owner = np.array(a), np.array(b), np.array(owner)
        s = self.pair_proba(Xs[a], Xs[b], None if aux is None else [aux[i] for i in a], None if aux is None else [aux[i] for i in b])
        return np.bincount(owner, weights=s) / np.bincount(owner)

    def score_probe(self, probe: dict[str, np.ndarray], references: dict[str, np.ndarray], probe_aux=None, refs_aux=None) -> float:
        """Live verification: one probe (blocks of 1-D vectors) vs the claimed user's enrolled reference blocks (2-D)."""
        P = self.transform({k: v[None, :] for k, v in probe.items()})
        R = self.transform(references)
        n = len(R)
        s = self.pair_proba(np.repeat(P, n, axis=0), R, None if probe_aux is None else [probe_aux] * n, refs_aux)
        return float(s.mean())

    def decide(self, score: float) -> bool:
        if self.threshold is None:
            raise ModelNotTrainedError("decision threshold has not been calibrated")
        return bool(score >= self.threshold)

    # ---- persistence ----------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"v": MODEL_FORMAT_VERSION, "kind": self.kind, "groups": self.groups, "use_minutiae": self.use_minutiae,
                     "seed": self.seed, "params": self.params, "scaler": self.scaler, "clf": self.clf,
                     "threshold": self.threshold, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: Path) -> "VerificationModel":
        if not Path(path).is_file():
            raise ModelNotTrainedError(f"no trained model at {path.name}")
        d = joblib.load(path)   # local, self-produced artifacts only
        m = cls(d["kind"], d["groups"], d["use_minutiae"], d["seed"], d["params"])
        m.scaler, m.clf, m.threshold, m.meta = d["scaler"], d["clf"], d["threshold"], d["meta"]
        return m

"""End-to-end, leak-free verification experiment: session split -> train -> calibrate threshold on VAL -> freeze -> test."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..training import VerificationModel
from ..verification import (assert_no_leakage, build_trials, select_references, split_by_session)
from .metrics import compute_eer, roc_data, verification_metrics


@dataclass
class ExperimentData:
    name: str
    modality: str                       # face | voice | fingerprint | fusion
    features: str                       # human-readable, e.g. "HOG+LBP"
    users: np.ndarray
    sessions: np.ndarray
    blocks: dict[str, np.ndarray]
    groups: dict[str, list[str]]
    aux: list | None = None
    use_minutiae: bool = False


@dataclass
class TrialOutputs:
    """Per-trial arrays kept so that hierarchical (AND) decisions can be computed on identical trials."""
    val: dict
    test: dict
    threshold: float
    model: VerificationModel | None = None


def _trial_block(trials, scores) -> dict:
    return {"probe": trials.probe, "claimed": trials.claimed, "labels": trials.labels, "scores": scores}


def run_verification_experiment(data: ExperimentData, classifier: str, seed: int = 42, refs_per_user: int = 5,
                                impostor_claims_per_probe: int | None = 1, max_genuine: int | None = 2000,
                                params: dict | None = None, save_to: Path | None = None) -> tuple[dict, TrialOutputs]:
    t0 = time.time()
    parts, dropped = split_by_session(data.users, data.sessions, on_insufficient="raise")
    X_all = np.hstack([data.blocks[b] for g in data.groups.values() for b in g])
    assert_no_leakage(parts, data.users, data.sessions, X_all)

    model = VerificationModel(classifier, data.groups, data.use_minutiae, seed, params)
    pair_stats = model.fit(data.blocks, data.users, data.sessions, parts["train"], data.aux, max_genuine)
    Xs = model.transform(data.blocks)

    rng = np.random.default_rng(seed)     # trials depend only on users/sessions -> identical across modalities
    refs = select_references(data.users, data.sessions, parts["train"], refs_per_user, rng)
    val_t = build_trials(data.users, parts["val"], refs, rng, impostor_claims_per_probe)
    test_t = build_trials(data.users, parts["test"], refs, rng, impostor_claims_per_probe)
    from ..verification import InsufficientDataError
    for nm, tr in (("validation", val_t), ("test", test_t)):
        if tr.stats["n_genuine"] == 0 or tr.stats["n_impostor"] == 0:
            raise InsufficientDataError(f"The {nm} partition has no genuine or no impostor trials (need >= 2 enrolled users).")

    val_s = model.score_trials(Xs, val_t.probe, val_t.claimed, refs, data.aux)
    eer_val, thr = compute_eer(val_t.labels, val_s)          # threshold chosen on validation ONLY
    model.threshold = thr                                    # ...then frozen
    test_s = model.score_trials(Xs, test_t.probe, test_t.claimed, refs, data.aux)

    test_m = verification_metrics(test_t.labels, test_s, thr)
    test_eer, _ = compute_eer(test_t.labels, test_s)
    roc = roc_data(test_t.labels, test_s)
    val_m = verification_metrics(val_t.labels, val_s, thr)
    n_users = len(set(data.users.astype(str)))
    warnings = []
    if n_users < 5:
        warnings.append(f"Only {n_users} identities: impostor diversity is very limited; results will not generalise to unseen people.")
    if test_t.stats["n_genuine"] < 50:
        warnings.append(f"Only {test_t.stats['n_genuine']} genuine test trials: FAR/FRR have wide confidence intervals (see *_ci95).")
    if pair_stats["genuine_cross_session_fraction"] < 0.5:
        warnings.append("Most training pairs are same-session (users have a single training session); more sessions would "
                        "teach the model session-to-session variation.")

    result = {
        "status": "evaluated", "name": data.name, "modality": data.modality, "features": data.features,
        "classifier": classifier, "params": {k: str(v) for k, v in model.params.items()},
        "dataset": {"n_rows": int(len(data.users)), "n_users": n_users, "users": sorted(set(data.users.astype(str))),
                    "rows_per_partition": {k: int(len(v)) for k, v in parts.items()}, "dropped_users": dropped,
                    "refs_per_user": refs_per_user},
        "training_pairs": pair_stats, "validation_trials": val_t.stats, "test_trials": test_t.stats,
        "threshold": thr, "threshold_source": "validation EER point, frozen before test evaluation",
        "validation": {**val_m, "eer": eer_val, "auc": roc_data(val_t.labels, val_s)["auc"]},
        "test": {**test_m, "eer_informational": test_eer, "auc": roc["auc"], "roc": roc},
        "warnings": warnings, "duration_s": round(time.time() - t0, 2),
    }
    if save_to is not None:
        model.save(save_to)
    return result, TrialOutputs(_trial_block(val_t, val_s), _trial_block(test_t, test_s), thr, model)


def evaluate_hierarchical(name: str, stages: list[tuple[str, TrialOutputs]]) -> dict:
    """Sequential AND policy (face -> voice -> fingerprint). Stages must come from experiments on the SAME aligned table,
    so trials are identical. Final accept = every stage passes. The composite ROC/EER use the *minimum margin*
    min_k(score_k - threshold_k) with decision threshold 0."""
    base = stages[0][1]
    for sname, out in stages[1:]:
        for part in ("val", "test"):
            for key in ("probe", "claimed", "labels"):
                if not np.array_equal(getattr(base, part)[key], getattr(out, part)[key]):
                    raise ValueError(f"stage '{sname}' was not evaluated on the same trials as '{stages[0][0]}'")
    res: dict = {"status": "evaluated", "name": name, "modality": "hierarchical", "policy": "AND (strict)",
                 "stages": [{"stage": i + 1, "name": n, "threshold": o.threshold} for i, (n, o) in enumerate(stages)]}
    for part in ("val", "test"):
        labels = getattr(base, part)["labels"]
        margins = np.min([getattr(o, part)["scores"] - o.threshold for _, o in stages], axis=0)
        m = verification_metrics(labels, margins, 0.0)
        # which stage rejected first (sequential flow)
        first_fail = np.full(len(labels), -1)
        for k in reversed(range(len(stages))):
            first_fail = np.where(getattr(stages[k][1], part)["scores"] < stages[k][1].threshold, k, first_fail)
        rej = {stages[k][0]: {"genuine_rejected": int(((first_fail == k) & labels.astype(bool)).sum()),
                              "impostor_rejected": int(((first_fail == k) & ~labels.astype(bool)).sum())} for k in range(len(stages))}
        eer, _ = compute_eer(labels, margins)
        key = "validation" if part == "val" else "test"
        res[key] = {**m, "eer_informational": eer, "auc": roc_data(labels, margins)["auc"], "rejected_at_stage": rej}
        if part == "test":
            res[key]["roc"] = roc_data(labels, margins)
    return res

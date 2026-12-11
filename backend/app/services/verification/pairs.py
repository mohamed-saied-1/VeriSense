"""Session-aware splitting, leakage checks, genuine/impostor pair + trial construction, pairwise features."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PARTITIONS = ("train", "val", "test")
MIN_SESSIONS = 3


class InsufficientDataError(ValueError):
    """Not enough real data to run a leak-free experiment (the API surfaces this as 'more samples required')."""


class LeakageError(AssertionError):
    pass


# --------------------------------------------------------------------------- splitting
def split_by_session(users: np.ndarray, sessions: np.ndarray, on_insufficient: str = "raise") -> tuple[dict, list[str]]:
    """Per user, sessions are ordered (session ids must sort chronologically, e.g. 's001'): the last session is test,
    the one before it is validation, everything earlier is train. Whole sessions never straddle partitions.
    Returns (partition -> row indices, dropped users)."""
    users, sessions = np.asarray(users).astype(str), np.asarray(sessions).astype(str)
    parts: dict[str, list[int]] = {p: [] for p in PARTITIONS}
    short: list[str] = []
    for u in sorted(set(users)):
        rows = np.nonzero(users == u)[0]
        order = sorted(set(sessions[rows]))
        if len(order) < MIN_SESSIONS:
            short.append(u)
            continue
        assign = {s: "train" for s in order[:-2]} | {order[-2]: "val", order[-1]: "test"}
        for r in rows:
            parts[assign[sessions[r]]].append(int(r))
    if short and on_insufficient == "raise":
        raise InsufficientDataError(
            f"Users {short} have fewer than {MIN_SESSIONS} capture sessions; session-aware train/val/test splitting needs "
            f"at least {MIN_SESSIONS} separate sessions per user. Record more sessions (or exclude these users).")
    out = {p: np.array(sorted(v), dtype=int) for p, v in parts.items()}
    if any(len(v) == 0 for v in out.values()):
        raise InsufficientDataError("No data left for at least one partition after session-aware splitting.")
    return out, short


def assert_no_leakage(partitions: dict, users: np.ndarray, sessions: np.ndarray, X: np.ndarray | None = None) -> None:
    """Raise LeakageError if a row, a (user, session) group, or an identical feature vector appears in two partitions."""
    seen_rows: dict[int, str] = {}
    seen_groups: dict[tuple, str] = {}
    seen_hash: dict[bytes, str] = {}
    for name, idx in partitions.items():
        for r in idx:
            r = int(r)
            if r in seen_rows:
                raise LeakageError(f"row {r} appears in both '{seen_rows[r]}' and '{name}'")
            seen_rows[r] = name
            g = (str(users[r]), str(sessions[r]))
            if seen_groups.setdefault(g, name) != name:
                raise LeakageError(f"session {g} appears in both '{seen_groups[g]}' and '{name}'")
            if X is not None:
                h = np.ascontiguousarray(X[r]).tobytes()
                if seen_hash.setdefault(h, name) != name:
                    raise LeakageError(f"duplicate biometric sample (row {r}) appears in both '{seen_hash[h]}' and '{name}'")


# --------------------------------------------------------------------------- pairs (training)
@dataclass
class PairSet:
    a: np.ndarray
    b: np.ndarray
    labels: np.ndarray       # 1 genuine / 0 impostor
    stats: dict


def build_training_pairs(users: np.ndarray, sessions: np.ndarray, idx: np.ndarray, rng: np.random.Generator,
                         max_genuine: int | None = 2000, neg_ratio: float = 1.0) -> PairSet:
    """Balanced genuine/impostor pairs among rows `idx` (all from the training partition).
    Genuine: two *different* rows of one user, cross-session when the user has several sessions, otherwise same-session.
    Impostor: rows of two different users. Pairs are unique and never (i, i)."""
    users = np.asarray(users).astype(str)
    sessions = np.asarray(sessions).astype(str)
    idx = np.asarray(idx)
    uniq = sorted(set(users[idx]))
    per_user_cap = None if max_genuine is None else max(1, max_genuine // max(len(uniq), 1))
    gen: list[tuple[int, int]] = []
    n_cross = 0
    for u in uniq:
        rows = idx[users[idx] == u]
        combos = [(int(rows[i]), int(rows[j])) for i in range(len(rows)) for j in range(i + 1, len(rows))]
        cross = [c for c in combos if sessions[c[0]] != sessions[c[1]]]
        pool = cross if cross else combos
        if per_user_cap is not None and len(pool) > per_user_cap:
            pool = [pool[k] for k in rng.choice(len(pool), per_user_cap, replace=False)]
        n_cross += sum(sessions[a] != sessions[b] for a, b in pool)
        gen.extend(pool)
    if not gen:
        raise InsufficientDataError("Need at least two samples of one user in the training sessions to build genuine pairs.")
    if len(uniq) < 2:
        raise InsufficientDataError("Need at least two users to build impostor pairs.")
    n_imp = max(1, int(round(neg_ratio * len(gen))))
    imp: set[tuple[int, int]] = set()
    by_user = {u: idx[users[idx] == u] for u in uniq}
    tries = 0
    while len(imp) < n_imp and tries < n_imp * 50:
        tries += 1
        u, v = rng.choice(len(uniq), 2, replace=False)
        i, j = int(rng.choice(by_user[uniq[u]])), int(rng.choice(by_user[uniq[v]]))
        imp.add((min(i, j), max(i, j)))
    pairs = gen + sorted(imp)
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    labels = np.array([1] * len(gen) + [0] * len(imp))
    assert not np.any(a == b)
    return PairSet(a, b, labels, {"n_genuine": len(gen), "n_impostor": len(imp),
                                  "genuine_cross_session_fraction": round(n_cross / len(gen), 3)})


# --------------------------------------------------------------------------- trials (validation / test)
@dataclass
class Trials:
    probe: np.ndarray
    claimed: np.ndarray
    labels: np.ndarray
    stats: dict


def select_references(users: np.ndarray, sessions: np.ndarray, train_idx: np.ndarray, refs_per_user: int,
                      rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Enrolment references per user, drawn round-robin across that user's training sessions."""
    users, sessions = np.asarray(users).astype(str), np.asarray(sessions).astype(str)
    refs: dict[str, np.ndarray] = {}
    for u in sorted(set(users[train_idx])):
        rows = train_idx[users[train_idx] == u]
        pools = {s: list(rng.permutation(rows[sessions[rows] == s])) for s in sorted(set(sessions[rows]))}
        chosen: list[int] = []
        while len(chosen) < refs_per_user and any(pools.values()):
            for s in pools:
                if pools[s] and len(chosen) < refs_per_user:
                    chosen.append(int(pools[s].pop()))
        refs[u] = np.array(chosen, dtype=int)
    return refs


def build_trials(users: np.ndarray, probe_idx: np.ndarray, refs: dict[str, np.ndarray], rng: np.random.Generator,
                 impostor_claims_per_probe: int | None = 1) -> Trials:
    """Verification trials: (probe sample, claimed identity). Genuine = probe belongs to the claimed user.
    Default is ONE impostor claim per probe -> balanced classes, so accuracy is not inflated by negatives.
    Pass None to test every impostor claim (full cross-trial; heavily negative-skewed)."""
    users = np.asarray(users).astype(str)
    probe, claimed, labels = [], [], []
    skipped = 0
    for p in probe_idx:
        v = users[p]
        if v not in refs:
            skipped += 1
            continue
        probe.append(int(p)); claimed.append(v); labels.append(1)
        others = [u for u in refs if u != v]
        if not others:
            continue
        k = len(others) if impostor_claims_per_probe is None else min(impostor_claims_per_probe, len(others))
        for u in rng.choice(others, k, replace=False):
            probe.append(int(p)); claimed.append(str(u)); labels.append(0)
    lab = np.array(labels)
    stats = {"n_trials": len(lab), "n_genuine": int(lab.sum()), "n_impostor": int((1 - lab).sum()),
             "probes_skipped_no_enrolment": skipped}
    return Trials(np.array(probe, dtype=int), np.array(claimed), lab, stats)


# --------------------------------------------------------------------------- pairwise representation
def pair_features(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """[|a-b|, a*b, cosine, euclidean, mean-L1] per row pair (symmetric in a, b)."""
    A, B = np.atleast_2d(A).astype(np.float64), np.atleast_2d(B).astype(np.float64)
    diff = np.abs(A - B)
    prod = A * B
    cos = prod.sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)
    return np.hstack([diff, prod, cos[:, None], np.linalg.norm(A - B, axis=1)[:, None], diff.mean(1)[:, None]])

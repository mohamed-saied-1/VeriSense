"""Training + evaluation runs (background jobs). Results are real outputs of run_verification_experiment only."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from ..core.config import get_settings
from ..database import session_factory
from .dataset import load_tables
from .evaluation import ExperimentData, MetricError, evaluate_hierarchical, run_verification_experiment
from .fusion import align_modalities
from .verification import InsufficientDataError

log = logging.getLogger("verisense.runs")

# key -> (modality, human features, groups, use_minutiae)
FACE_EXPS = {
    "face_hog": ("face", "HOG", {"face": ["hog"]}),
    "face_lbp": ("face", "LBP", {"face": ["lbp"]}),
    "face_hog_lbp": ("face", "HOG+LBP", {"face": ["hog", "lbp"]}),
}
VOICE_EXP = ("voice", "MFCC+ZCR+RMS", {"voice": ["voice"]})
FP_EXP = ("fingerprint", "Gabor ridge + minutiae", {"fp": ["fp"]})
FUSION2 = ("fusion", "HOG+LBP | MFCC+ZCR+RMS (early fusion)", {"face": ["hog", "lbp"], "voice": ["voice"]})
FUSION3 = ("fusion", "HOG+LBP | MFCC+ZCR+RMS | fingerprint (early fusion)", {"face": ["hog", "lbp"], "voice": ["voice"], "fingerprint": ["fp"]})
TARGETS = ("face", "voice", "fusion", "fingerprint")

JOBS: dict[str, dict] = {}
_lock = threading.Lock()


def models_dir() -> Path:
    p = get_settings().artifacts_dir / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def index_path() -> Path:
    return get_settings().artifacts_dir / "results_index.json"


def load_index() -> dict:
    p = index_path()
    return json.loads(p.read_text()) if p.is_file() else {}


def _dump(obj) -> str:
    return json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o), indent=1)


# ----------------------------------------------------------------------------- jobs
def create_job(kind: str) -> dict:
    job = {"id": uuid.uuid4().hex[:10], "kind": kind, "status": "queued", "progress": 0.0, "message": "Queued", "run_id": None, "error": None}
    with _lock:
        JOBS[job["id"]] = job
    return job


def update_job(job_id: str, **kw) -> None:
    with _lock:
        JOBS[job_id].update(kw)


def get_job(job_id: str) -> dict | None:
    with _lock:
        j = JOBS.get(job_id)
        return dict(j) if j else None


# ----------------------------------------------------------------------------- views
def _own_view(tables, mod):
    t = tables[mod]
    return {"users": t["users"], "sessions": t["sessions"], "blocks": t["blocks"], "aux": t["aux"], "table": f"{mod} samples (unaligned)"}


def _aligned_view(tables, mods):
    al = align_modalities({m: {"users": tables[m]["users"], "sessions": tables[m]["sessions"]} for m in mods})
    if len(al.users) == 0:
        return None
    blocks, aux = {}, None
    for m in mods:
        for b, v in tables[m]["blocks"].items():
            blocks[b] = v[al.index[m]]
        if tables[m]["aux"] is not None:
            aux = [tables[m]["aux"][i] for i in al.index[m]]
    return {"users": al.users, "sessions": al.sessions, "blocks": blocks, "aux": aux,
            "table": "aligned " + "+".join(mods) + f" ({len(al.users)} paired rows)", "skipped": al.skipped}


# ----------------------------------------------------------------------------- suite
def run_suite(job_id: str, classifiers: list[str], targets: list[str], seed: int) -> None:
    db = session_factory()()
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    results: list[dict] = []
    try:
        update_job(job_id, status="running", message="Loading enrolled feature templates", run_id=run_id)
        tables = load_tables(db)
        have = set(tables)
        fv = _aligned_view(tables, ["face", "voice"]) if {"face", "voice"} <= have else None
        fvp = _aligned_view(tables, ["face", "voice", "fingerprint"]) if {"face", "voice", "fingerprint"} <= have else None
        steps_total = max(1, len(classifiers) * (len([t for t in targets if t == "face"]) * 3 + 1 + 1 + 1 + 1 + 4))
        done = {"n": 0}

        def run_one(key, name, clf, view, spec, outs, use_min=False, save=True):
            modality, feats, groups = spec
            done["n"] += 1
            update_job(job_id, progress=min(0.99, done["n"] / steps_total), message=f"{name} [{clf.upper()}]")
            if view is None:
                results.append({"status": "not_evaluated", "key": f"{key}.{clf}", "name": name, "modality": modality, "classifier": clf,
                                "reason": "Required modality data is missing (no enrolled samples, or no sessions containing every modality)."})
                return
            data = ExperimentData(name, modality, feats, view["users"], view["sessions"], view["blocks"], groups,
                                  view["aux"] if use_min else None, use_min)
            try:
                res, out = run_verification_experiment(data, clf, seed, save_to=(models_dir() / f"{key}.{clf}.joblib") if save else None)
                res.update({"key": f"{key}.{clf}", "table": view["table"]})
                results.append(res); outs[key] = out
            except (InsufficientDataError, MetricError) as exc:
                results.append({"status": "not_evaluated", "key": f"{key}.{clf}", "name": name, "modality": modality, "classifier": clf,
                                "reason": str(exc), "table": view["table"]})
            except Exception as exc:  # noqa: BLE001
                log.exception("experiment %s failed", key)
                results.append({"status": "failed", "key": f"{key}.{clf}", "name": name, "modality": modality, "classifier": clf,
                                "reason": f"{type(exc).__name__}: {exc}"})

        for clf in classifiers:
            outs: dict = {}
            fp_view = _own_view(tables, "fingerprint") if "fingerprint" in have else None
            if "face" in targets:
                base = fv or (_own_view(tables, "face") if "face" in have else None)
                for k, spec in FACE_EXPS.items():
                    run_one(k, {"face_hog": "Face + HOG", "face_lbp": "Face + LBP", "face_hog_lbp": "Face + HOG + LBP"}[k], clf, base, spec, outs)
            if "voice" in targets:
                run_one("voice", "Voice + MFCC + ZCR + RMS", clf, fv or (_own_view(tables, "voice") if "voice" in have else None), VOICE_EXP, outs)
            if "fusion" in targets:
                run_one("fusion_face_voice", "Face + Voice Early Fusion", clf, fv, FUSION2, outs)
            if "fingerprint" in targets:
                run_one("fingerprint", "Fingerprint-only", clf, fp_view, FP_EXP, outs, use_min=True)
            if "face" in targets and "voice" in targets:
                if "face_hog_lbp" in outs and "voice" in outs:
                    h = evaluate_hierarchical("Hierarchical Face → Voice", [("face", outs["face_hog_lbp"]), ("voice", outs["voice"])])
                    h.update({"key": f"hier_face_voice.{clf}", "classifier": clf, "table": fv["table"]})
                    results.append(h)
                else:
                    results.append({"status": "not_evaluated", "key": f"hier_face_voice.{clf}", "name": "Hierarchical Face → Voice",
                                    "modality": "hierarchical", "classifier": clf, "reason": "Face and voice stage models could not both be evaluated."})
            if fvp is not None and {"face", "voice", "fingerprint", "fusion"} <= set(targets):
                o3: dict = {}
                run_one("face_hog_lbp@3", "Face (3-modality table)", clf, fvp, FACE_EXPS["face_hog_lbp"], o3, save=False)
                run_one("voice@3", "Voice (3-modality table)", clf, fvp, VOICE_EXP, o3, save=False)
                run_one("fingerprint@3", "Fingerprint (3-modality table)", clf, fvp, FP_EXP, o3, use_min=True, save=False)
                run_one("fusion_three", "Face + Voice + Fingerprint Early Fusion", clf, fvp, FUSION3, o3)
                if {"face_hog_lbp@3", "voice@3", "fingerprint@3"} <= set(o3):
                    h = evaluate_hierarchical("Hierarchical Face → Voice → Fingerprint",
                                              [("face", o3["face_hog_lbp@3"]), ("voice", o3["voice@3"]), ("fingerprint", o3["fingerprint@3"])])
                    h.update({"key": f"hier_face_voice_fingerprint.{clf}", "classifier": clf, "table": fvp["table"]})
                    results.append(h)
            elif "fingerprint" in targets and "voice" in targets and "face" in targets:
                results.append({"status": "not_evaluated", "key": f"hier_face_voice_fingerprint.{clf}", "name": "Hierarchical Face → Voice → Fingerprint",
                                "modality": "hierarchical", "classifier": clf,
                                "reason": "No participants have face, voice AND fingerprint samples captured in the same sessions."})

        run_dir = get_settings().artifacts_dir / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "results.json").write_text(_dump({"run_id": run_id, "created": time.time(), "seed": seed, "classifiers": classifiers,
                                                      "targets": targets, "results": results}))
        idx = load_index()
        for r in results:
            idx[r["key"]] = {**r, "run_id": run_id, "evaluated_at": time.time()}
        index_path().write_text(_dump(idx))
        update_job(job_id, status="completed", progress=1.0, message="Completed", run_id=run_id)
    except Exception as exc:  # noqa: BLE001
        log.exception("training run failed")
        update_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}", message="Failed")
    finally:
        db.close()

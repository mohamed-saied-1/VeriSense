"""Inference: single-modality, early-fusion and hierarchical verification against enrolled references."""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
from sqlalchemy.orm import Session

from .dataset import get_setting, load_tables, paired_reference_set, process_upload, reference_set
from .runs import models_dir
from .training import ModelNotTrainedError, VerificationModel


class NotEnrolledError(RuntimeError):
    pass


@lru_cache(maxsize=32)
def _load(path: str, mtime: float) -> VerificationModel:
    return VerificationModel.load(__import__("pathlib").Path(path))


def get_model(key: str) -> VerificationModel:
    path = models_dir() / f"{key}.joblib"
    if not path.is_file():
        raise ModelNotTrainedError(key)
    return _load(str(path), path.stat().st_mtime)


def threshold_for(db: Session, key: str, model: VerificationModel) -> float:
    return float(get_setting(db, "threshold_overrides", {}).get(key, model.threshold))


def _stage(name: str, status: str, **kw) -> dict:
    return {"stage": name, "status": status, "score": None, "threshold": None, "model_key": None, "classifier": None,
            "quality": None, "reasons": [], "explanation": "", "processing_ms": 0.0, **kw}


def _explain(label: str, score: float, thr: float, n: int, passed: bool) -> str:
    rel = "at or above" if passed else "below"
    return (f"{label} score {score:.3f} is {rel} the decision threshold {thr:.3f} "
            f"(mean over {n} enrolled reference sample{'s' if n != 1 else ''}) -> {'accepted' if passed else 'rejected'}.")


def verify_modality(db: Session, participant_id: str, modality: str, data: bytes, clf: str, tables: dict | None = None) -> dict:
    t0 = time.perf_counter()
    key = {"face": f"face_hog_lbp.{clf}", "voice": f"voice.{clf}", "fingerprint": f"fingerprint.{clf}"}[modality]
    proc = process_upload(modality, data)
    if not proc.ok:
        return _stage(modality, "failed", quality=proc.quality, reasons=proc.quality.get("reasons", []), model_key=key, classifier=clf,
                      explanation=f"Input rejected by quality checks ({', '.join(proc.quality.get('reasons', []))}); no score was computed.",
                      processing_ms=(time.perf_counter() - t0) * 1000)
    model = get_model(key)
    tables = tables if tables is not None else load_tables(db, participant_id)
    ref = reference_set(tables, modality, participant_id)
    if ref is None:
        raise NotEnrolledError(f"Participant has no enrolled {modality} samples.")
    blocks, aux = ref
    probe = {b: proc.arrays[b] for b in blocks}
    score = model.score_probe(probe, blocks, proc.arrays.get("minutiae"), aux)
    thr = threshold_for(db, key, model)
    passed = score >= thr
    return _stage(modality, "passed" if passed else "failed", score=score, threshold=thr, model_key=key, classifier=clf,
                  quality=proc.quality, explanation=_explain(modality.capitalize(), score, thr, len(next(iter(blocks.values()))), passed),
                  processing_ms=(time.perf_counter() - t0) * 1000)


def verify_fusion(db: Session, participant_id: str, face: bytes, voice: bytes, clf: str) -> dict:
    t0 = time.perf_counter()
    key = f"fusion_face_voice.{clf}"
    pf, pv = process_upload("face", face), process_upload("voice", voice)
    if not (pf.ok and pv.ok):
        bad = {"face": pf.quality, "voice": pv.quality}
        reasons = [f"{m}:{r}" for m, p in (("face", pf), ("voice", pv)) if not p.ok for r in p.quality.get("reasons", [])]
        return _stage("fusion", "failed", quality=bad, reasons=reasons, model_key=key, classifier=clf,
                      explanation="One input failed quality checks; fusion needs both modalities, so no score was computed.",
                      processing_ms=(time.perf_counter() - t0) * 1000)
    model = get_model(key)
    ref = paired_reference_set(load_tables(db, participant_id), participant_id, ("face", "voice"))
    if ref is None:
        raise NotEnrolledError("Participant has no capture session containing both face and voice samples.")
    blocks, _ = ref
    probe = {**{b: pf.arrays[b] for b in ("hog", "lbp")}, "voice": pv.arrays["voice"]}
    score = model.score_probe(probe, blocks)
    thr = threshold_for(db, key, model)
    passed = score >= thr
    return _stage("fusion", "passed" if passed else "failed", score=score, threshold=thr, model_key=key, classifier=clf,
                  quality={"face": pf.quality, "voice": pv.quality},
                  explanation=_explain("Early-fusion (face+voice feature vector)", score, thr, len(blocks["voice"]), passed),
                  processing_ms=(time.perf_counter() - t0) * 1000)


def verify_hierarchical(db: Session, participant, inputs: dict[str, bytes | None], clf: str) -> dict:
    """Strict AND policy: face -> voice -> (fingerprint when the participant is enrolled under the three-factor policy)."""
    t0 = time.perf_counter()
    required = ["face", "voice"] + (["fingerprint"] if participant.fingerprint_required else [])
    tables = load_tables(db, participant.id)
    stages, rejected = [], False
    for m in required:
        if rejected:
            stages.append(_stage(m, "skipped", reasons=["earlier_stage_failed"], classifier=clf,
                                 explanation="Not evaluated: the strict AND policy already rejected this request."))
            continue
        if inputs.get(m) is None:
            st = _stage(m, "failed", reasons=["missing_input"], classifier=clf,
                        explanation=f"No {m} input was supplied; a required modality can never be skipped or assumed.")
        else:
            st = verify_modality(db, participant.id, m, inputs[m], clf, tables)
        stages.append(st)
        rejected = st["status"] != "passed"
    if not participant.fingerprint_required:
        stages.append(_stage("fingerprint", "skipped", reasons=["not_required_by_policy"], classifier=clf,
                             explanation="Fingerprint is not required for this participant's policy."))
    accepted = all(s["status"] == "passed" for s in stages if s["stage"] in required)
    return {"stages": stages, "accepted": accepted, "policy": "AND (strict)", "required": required,
            "processing_ms": (time.perf_counter() - t0) * 1000}

from __future__ import annotations

import csv
import io
import json

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from ...database import get_db
from ...models import Sample
from ...schemas import JobOut, TrainRequest
from ...services.runs import create_job, get_job, load_index, models_dir, run_suite

router = APIRouter(prefix="/api", tags=["training & evaluation"])

CATALOG = [("face_hog", "Face + HOG", "face"), ("face_lbp", "Face + LBP", "face"), ("face_hog_lbp", "Face + HOG + LBP", "face"),
           ("voice", "Voice + MFCC + ZCR + RMS", "voice"), ("fusion_face_voice", "Face + Voice Early Fusion", "fusion"),
           ("hier_face_voice", "Hierarchical Face → Voice", "hierarchical"),
           ("hier_face_voice_fingerprint", "Hierarchical Face → Voice → Fingerprint", "hierarchical"),
           ("fingerprint", "Fingerprint-only", "fingerprint"), ("fusion_three", "Face + Voice + Fingerprint Early Fusion", "fusion")]


@router.post("/training/run", response_model=JobOut, status_code=202)
def start_training(body: TrainRequest, bg: BackgroundTasks, db: Session = Depends(get_db)):
    if db.query(Sample).count() == 0:
        raise HTTPException(409, "No enrolled samples yet. Enrol participants (face / voice / fingerprint) before training.")
    job = create_job("training")
    bg.add_task(run_suite, job["id"], list(body.classifiers), list(body.targets), body.seed)
    return job


@router.get("/training/jobs/{job_id}", response_model=JobOut)
def job_status(job_id: str):
    j = get_job(job_id)
    if j is None:
        raise HTTPException(404, "Unknown job.")
    return j


@router.get("/evaluation/runs")
def runs():
    """Training history: one entry per run (newest first), summarised from the stored run files."""
    from ...core.config import get_settings
    out = []
    for f in sorted((get_settings().artifacts_dir / "runs").glob("*/results.json"), reverse=True):
        d = json.loads(f.read_text())
        res = d.get("results", [])
        out.append({"run_id": d["run_id"], "created": d.get("created"), "classifiers": d.get("classifiers"), "targets": d.get("targets"),
                    "n_results": len(res), "n_evaluated": sum(r.get("status") == "evaluated" for r in res),
                    "n_not_evaluated": sum(r.get("status") == "not_evaluated" for r in res), "n_failed": sum(r.get("status") == "failed" for r in res)})
    return out


@router.get("/models")
def model_status():
    idx = load_index()
    out = []
    for p in sorted(models_dir().glob("*.joblib")):
        key = p.stem
        r = idx.get(key, {})
        out.append({"key": key, "trained": True, "classifier": r.get("classifier"), "modality": r.get("modality"), "features": r.get("features"),
                    "status": r.get("status"), "threshold": r.get("threshold"), "params": r.get("params"),
                    "training_pairs": r.get("training_pairs"), "evaluated_at": r.get("evaluated_at")})
    return out


def _strip(r: dict) -> dict:
    r = json.loads(json.dumps(r))
    if isinstance(r.get("test"), dict):
        r["test"].pop("roc", None)
    return r


@router.get("/evaluation/results")
def results(modality: str | None = None, classifier: str | None = None, run_id: str | None = None, full: bool = False):
    items = [r for r in load_index().values()
             if (modality is None or r.get("modality") == modality) and (classifier is None or r.get("classifier") == classifier)
             and (run_id is None or r.get("run_id") == run_id)]
    return [r if full else _strip(r) for r in sorted(items, key=lambda r: r["key"])]


@router.get("/evaluation/catalog")
def catalog():
    """Every required comparison with its real status; anything not run shows 'Not Evaluated Yet'."""
    idx = load_index()
    rows = []
    for key, name, modality in CATALOG:
        for clf in ("svm", "rf"):
            r = idx.get(f"{key}.{clf}")
            row = {"key": f"{key}.{clf}", "name": name, "modality": modality, "classifier": clf,
                   "status": r["status"] if r else "not_evaluated_yet", "label": "Evaluated" if r and r["status"] == "evaluated" else "Not Evaluated Yet",
                   "reason": (r or {}).get("reason")}
            if r and r["status"] == "evaluated":
                t = r["test"]
                row.update({k: t.get(k) for k in ("accuracy", "precision", "recall", "f1", "far", "frr", "auc")} | {"eer": t.get("eer_informational")})
            rows.append(row)
    return rows


@router.get("/evaluation/results/{key}")
def result(key: str):
    r = load_index().get(key)
    if r is None:
        raise HTTPException(404, "Not Evaluated Yet: no result for this experiment.")
    return r


@router.get("/evaluation/results/{key}/confusion")
def confusion(key: str):
    r = result(key)
    if r["status"] != "evaluated":
        raise HTTPException(404, r.get("reason", "Not Evaluated Yet"))
    return {"key": key, "labels": ["impostor", "genuine"], "test": r["test"]["confusion_matrix"], "validation": r["validation"]["confusion_matrix"],
            "threshold": r["test"]["threshold"], "n_genuine": r["test"]["n_genuine"], "n_impostor": r["test"]["n_impostor"]}


@router.get("/evaluation/results/{key}/roc")
def roc(key: str):
    r = result(key)
    if r["status"] != "evaluated":
        raise HTTPException(404, r.get("reason", "Not Evaluated Yet"))
    return {"key": key, **r["test"]["roc"], "eer": r["test"]["eer_informational"]}


@router.get("/evaluation/export")
def export(format: str = Query("json", pattern="^(json|csv)$")):
    items = sorted(load_index().values(), key=lambda r: r["key"])
    if format == "json":
        return Response(json.dumps(items, indent=1), media_type="application/json",
                        headers={"Content-Disposition": "attachment; filename=verisense_results.json"})
    cols = ["key", "name", "modality", "features", "classifier", "status", "table", "n_test_genuine", "n_test_impostor", "threshold", "accuracy",
            "balanced_accuracy", "precision", "recall", "f1", "far", "frr", "eer", "auc", "tp", "fn", "fp", "tn", "reason"]
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=cols); w.writeheader()
    for r in items:
        t = r.get("test") or {}
        cm = t.get("confusion_matrix", {})
        w.writerow({"key": r["key"], "name": r.get("name"), "modality": r.get("modality"), "features": r.get("features"), "classifier": r.get("classifier"),
                    "status": r["status"], "table": r.get("table"), "n_test_genuine": t.get("n_genuine"), "n_test_impostor": t.get("n_impostor"),
                    "threshold": t.get("threshold"), "accuracy": t.get("accuracy"), "balanced_accuracy": t.get("balanced_accuracy"),
                    "precision": t.get("precision"), "recall": t.get("recall"), "f1": t.get("f1"), "far": t.get("far"), "frr": t.get("frr"),
                    "eer": t.get("eer_informational"), "auc": t.get("auc"), **cm, "reason": r.get("reason")})
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=verisense_results.csv"})

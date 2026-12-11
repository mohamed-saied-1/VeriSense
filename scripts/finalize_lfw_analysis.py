"""Finalize quality-adaptive diagnostics for a completed LFW research run."""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
import joblib
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"backend"))
from app.lfw_research import fit_quality_thresholds, minimum_quality_failure, quality_category, score_summary
from app.model_registry import validate_face_artifact
from app.verification import _threshold_rates

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def load_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))

def main(run_id, source_id):
    root=ROOT/"data"/"experiments"/"lfw_classical_adaptive"
    run=root/run_id;source=root/source_id
    split=load_json(run/"identity_split.json")
    overlap={"train_validation":sorted(set(split["train"])&set(split["validation"])),
             "train_test":sorted(set(split["train"])&set(split["test"])),
             "validation_test":sorted(set(split["validation"])&set(split["test"]))}
    if any(overlap.values()):raise AssertionError(f"Identity leakage: {overlap}")
    comparison=load_json(run/"comparison.json")
    # Recompute the category-policy summary from persisted validation trials so
    # reported rates correspond exactly to the stored POOR threshold floor.
    for key in ("hog_svm","hog_random_forest","lbp_svm","lbp_random_forest","combined_svm","combined_random_forest"):
        vpath=run/f"validation_{key}.json"
        val=load_json(vpath)
        rows=[]
        with (run/f"validation_trials_{key}.csv").open(encoding="utf-8",newline="") as f:
            for row in csv.DictReader(f):
                row["label"]=int(row["label"]);row["score"]=float(row["score"])
                row["quality"]=json.loads(row["quality"])
                rows.append(row)
        global_threshold=float(val["threshold"])
        fresh=fit_quality_thresholds(rows,global_threshold)
        old=val["threshold_policy"]
        policy={**old,**fresh}
        val["threshold_policy"]=policy
        vpath.write_text(json.dumps(val,indent=2,sort_keys=True),encoding="utf-8")
        artifact_path=run/"models"/f"{key}.joblib"
        artifact=joblib.load(artifact_path)
        artifact["threshold_policy"]=policy
        artifact["artifact_metadata"]["threshold_policy"]=policy
        joblib.dump(artifact,artifact_path,compress=3)
    global_leader=comparison["selected_candidate"]
    combined_path=run/"models"/"combined_svm.joblib"
    compatible=validate_face_artifact(combined_path)
    val=load_json(run/"validation_combined_svm.json")
    policy=val["threshold_policy"]
    thresholds={k:float(v["threshold"]) for k,v in policy["categories"].items()}
    category_curves={}
    with (run/"validation_trials_combined_svm.csv").open(encoding="utf-8",newline="") as f:
        validation_rows=list(csv.DictReader(f))
    for category in ("GOOD","ACCEPTABLE","POOR"):
        subset=[r for r in validation_rows if quality_category(json.loads(r["quality"]),policy["quality_boundaries"])==category]
        labels=np.asarray([int(r["label"]) for r in subset]);scores=np.asarray([float(r["score"]) for r in subset])
        category_curves[category]=[{"threshold":float(t),"far":_threshold_rates(labels,scores,float(t))[0],
            "frr":_threshold_rates(labels,scores,float(t))[1]} for t in np.unique(scores)]
    (run/"quality_category_far_frr_curves.json").write_text(json.dumps(category_curves,indent=2),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(9,5))
    for category,curve in category_curves.items():
        ax.plot([p["threshold"] for p in curve],[p["far"] for p in curve],label=f"{category} FAR")
        ax.plot([p["threshold"] for p in curve],[p["frr"] for p in curve],linestyle="--",label=f"{category} FRR")
    ax.set(xlabel="Threshold",ylabel="Rate",title="Combined SVM validation FAR / FRR by quality category")
    ax.set_ylim(0,1);ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(run/"plots"/"quality_adaptive_far_frr.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    curve=json.loads((run/"validation_far_frr_curves.json").read_text())["combined_svm"]
    ax.plot([x["threshold"] for x in curve],[x["far"] for x in curve],label="FAR")
    ax.plot([x["threshold"] for x in curve],[x["frr"] for x in curve],linestyle="--",label="FRR")
    ax.set(xlabel="Threshold",ylabel="Rate",title="Backend-compatible Combined SVM validation FAR / FRR")
    ax.set_ylim(0,1);ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(run/"plots"/"combined_svm_validation_far_frr.png",dpi=160);plt.close(fig)
    (run/"adaptive_threshold_policy.json").write_text(json.dumps(policy,indent=2,sort_keys=True),encoding="utf-8")
    rows=[]
    with (run/"test_trials_combined_svm.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            row["label"]=int(row["label"]);row["score"]=float(row["score"])
            row["quality"]=json.loads(row["quality"])
            cat=quality_category(row["quality"],policy["quality_boundaries"])
            hard=minimum_quality_failure(row["quality"])
            threshold=None if hard else thresholds.get(cat,float(val["threshold"]))
            decision="RECAPTURE_REQUIRED" if hard else ("ACCEPTED" if row["score"]>=threshold else "REJECTED")
            row.update({"quality_category":cat,"adaptive_threshold":threshold,"adaptive_decision":decision})
            rows.append(row)
    evaluable=[r for r in rows if r["adaptive_decision"]!="RECAPTURE_REQUIRED"]
    tn=fp=fn=tp=0
    for r in evaluable:
        accepted=r["adaptive_decision"]=="ACCEPTED"
        if r["label"]==1 and accepted:tp+=1
        elif r["label"]==1:fn+=1
        elif accepted:fp+=1
        else:tn+=1
    far=fp/(fp+tn) if fp+tn else None
    frr=fn/(fn+tp) if fn+tp else None
    accuracy=(tp+tn)/len(evaluable) if evaluable else None
    adaptive_ranking=score_summary([r["label"] for r in evaluable],[r["score"] for r in evaluable]) if len({r["label"] for r in evaluable})==2 else None
    category_counts={cat:{"trials":sum(r["quality_category"]==cat for r in rows),
        "genuine":sum(r["quality_category"]==cat and r["label"]==1 for r in rows),
        "impostor":sum(r["quality_category"]==cat and r["label"]==0 for r in rows),
        "fallback":policy["categories"].get(cat,{}).get("fallback",True),
        "threshold":thresholds.get(cat)} for cat in ("GOOD","ACCEPTABLE","POOR")}
    out={"policy_id":policy["policy_id"],"source_run_id":source_id,"evaluation_run_id":run_id,
      "global_threshold":float(val["threshold"]),"thresholds":thresholds,
      "quality_boundaries":policy["quality_boundaries"],"validation_category_evidence":policy["categories"],
      "test_category_counts":category_counts,"test_trials":len(rows),"evaluable_trials":len(evaluable),
      "recapture_required":len(rows)-len(evaluable),
      "recapture_by_label":{"genuine":sum(r["adaptive_decision"]=="RECAPTURE_REQUIRED" and r["label"]==1 for r in rows),
                            "impostor":sum(r["adaptive_decision"]=="RECAPTURE_REQUIRED" and r["label"]==0 for r in rows)},
      "confusion_matrix_on_evaluable":{"tn":tn,"fp":fp,"fn":fn,"tp":tp},
      "far_on_evaluable":far,"frr_on_evaluable":frr,"accuracy_on_evaluable":accuracy,
      "score_ranking_metrics_on_evaluable":{"auc":adaptive_ranking["auc"],"eer":adaptive_ranking["eer"],
        "eer_threshold_test_descriptive_only":adaptive_ranking["eer_threshold"]} if adaptive_ranking else None,
      "decision_source":"frozen category thresholds from validation; test used once for evaluation",
      "production_endpoint_uses_policy":False,
      "limitation":"Adaptive inference is an experiment policy only; current production verification remains unchanged and uses its configured global threshold."}
    (run/"adaptive_test_combined_svm.json").write_text(json.dumps(out,indent=2,sort_keys=True),encoding="utf-8")
    with (run/"adaptive_test_trials_combined_svm.csv").open("w",newline="",encoding="utf-8") as f:
        fields=[k for k in rows[0] if k not in ("quality",)]
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        for r in rows:
            v=dict(r);v["individual_reference_scores"]=json.dumps(json.loads(v["individual_reference_scores"])) if isinstance(v["individual_reference_scores"],str) else v["individual_reference_scores"]
            v["reference_sample_ids"]=v["reference_sample_ids"]
            w.writerow(v)
    # The global validation leader is HOG SVM, but only combined_svm meets the
    # current strict production loader's profile/dimension/schema contract.
    selection={"global_validation_leader":global_leader,
       "backend_compatible_candidate":"combined_svm",
       "selected_candidate_for_compatible_follow_up":"combined_svm",
       "selection_basis":"validation metrics only, constrained to the existing strict backend artifact contract (improved_v2 combined 8,110 descriptor, 16,221 pair vector, gallery_mean_v1 SVC)",
       "global_validation_metrics":comparison["results"][global_leader]["validation"],
       "compatible_candidate_validation_metrics":comparison["results"]["combined_svm"]["validation"],
       "compatible_candidate_artifact_sha256":compatible["sha256"],
       "compatible_candidate_threshold":compatible["threshold"],
       "test_results_not_used_for_selection":True,
       "production_activated":False,
       "adaptive_policy_runtime_integrated":False}
    (run/"candidate_selection.json").write_text(json.dumps(selection,indent=2,sort_keys=True),encoding="utf-8")
    comparison["global_validation_leader"]="hog_svm"
    comparison["backend_compatible_candidate"]="combined_svm"
    comparison["selected_candidate_for_compatible_follow_up"]="combined_svm"
    (run/"comparison.json").write_text(json.dumps(comparison,indent=2,sort_keys=True),encoding="utf-8")
    summary=load_json(run/"final_summary.json")
    summary["global_validation_leader"]="hog_svm"
    summary["backend_compatible_candidate"]="combined_svm"
    summary["selected_candidate_for_compatible_follow_up"]="combined_svm"
    hashes={p.name:digest(p) for p in (run/"models").glob("*.joblib")}
    (run/"candidate_artifact_hashes.json").write_text(json.dumps(hashes,indent=2,sort_keys=True),encoding="utf-8")
    selection["compatible_candidate_artifact_sha256"]=hashes["combined_svm.joblib"]
    (run/"candidate_selection.json").write_text(json.dumps(selection,indent=2,sort_keys=True),encoding="utf-8")
    summary["candidate_artifact_sha256"]=hashes
    (run/"final_summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True),encoding="utf-8")
    print(json.dumps({"selected_compatible_candidate":selection["selected_candidate_for_compatible_follow_up"],
        "global_validation_leader":global_leader,"candidate_threshold":compatible["threshold"],
        "adaptive_test_confusion":out["confusion_matrix_on_evaluable"],"adaptive_test_far":out["far_on_evaluable"],
        "adaptive_test_frr":out["frr_on_evaluable"],"adaptive_recapture_required":out["recapture_required"],
        "adaptive_quality_categories":out["test_category_counts"],"identity_overlap":overlap},indent=2))

if __name__=="__main__":
    if len(sys.argv)!=3:raise SystemExit("Usage: python scripts/finalize_lfw_analysis.py <run-id> <source-run-id>")
    main(sys.argv[1],sys.argv[2])

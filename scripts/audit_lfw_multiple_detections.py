"""Record production-Haar boxes for all ambiguous LFW samples and a review montage."""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
from collections import Counter
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"backend"))
from app.features import detect_face_regions

def iou(a,b):
    x=max(a["x"],b["x"]);y=max(a["y"],b["y"])
    r=min(a["x"]+a["width"],b["x"]+b["width"]);d=min(a["y"]+a["height"],b["y"]+b["height"])
    inter=max(0,r-x)*max(0,d-y)
    union=a["width"]*a["height"]+b["width"]*b["height"]-inter
    return inter/union if union else 0.0

def main(run_id):
    run=ROOT/"data/experiments/lfw_classical_adaptive"/run_id
    manifest_path=run/"sample_manifest.csv"
    dataset=ROOT/"datasets/face/LFW"
    ambiguous=[]; quality=[]
    with manifest_path.open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            try:q=json.loads(row["quality"] or "{}")
            except Exception:q={}
            if row["extraction_status"]!="excluded_ambiguous_multiple_detection":
                if row["usable"].lower()=="true":quality.append(q)
                continue
            path=dataset/Path(row["relative_path"])
            result=detect_face_regions(path.read_bytes())
            boxes=result["boxes"]
            selected=max(boxes,key=lambda b:b["width"]*b["height"])
            overlaps=[iou(boxes[i],boxes[j]) for i in range(len(boxes)) for j in range(i+1,len(boxes))]
            ambiguous.append({"sample_id":row["sample_id"],"identity_id":row["identity_id"],
                "relative_path":row["relative_path"],"source_sha256":row["source_sha256"],
                "boxes":boxes,"selected_largest_area_box":selected,
                "max_pairwise_iou":max(overlaps,default=0.0),"overlap_pairs_iou_gt_0_5":sum(x>.5 for x in overlaps)})
    (run/"ambiguous_detection_boxes.json").write_text(json.dumps(ambiguous,indent=2),encoding="utf-8")
    # Review a deterministic sample of ambiguous detections; all ambiguous samples remain excluded.
    rng=np.random.default_rng(20261108); selected_idx=sorted(rng.choice(len(ambiguous),size=min(32,len(ambiguous)),replace=False).tolist())
    cell_w,cell_h,cols=300,300,4;rows=(len(selected_idx)+cols-1)//cols
    montage=np.full((rows*cell_h,cols*cell_w,3),8,dtype=np.uint8)
    for pos,index in enumerate(selected_idx):
        rec=ambiguous[index];img=cv2.imread(str(dataset/Path(rec["relative_path"])),cv2.IMREAD_COLOR)
        scale=min(260/img.shape[1],240/img.shape[0]);w=max(1,int(img.shape[1]*scale));h=max(1,int(img.shape[0]*scale))
        view=cv2.resize(img,(w,h));canvas=np.zeros((250,280,3),dtype=np.uint8);ox=(280-w)//2;oy=4+(240-h)//2
        canvas[oy:oy+h,ox:ox+w]=view
        for box in rec["boxes"]:
            color=(0,165,255);thick=2
            if box==rec["selected_largest_area_box"]:color=(255,220,0);thick=3
            p1=(ox+int(box["x"]*scale),oy+int(box["y"]*scale));p2=(ox+int((box["x"]+box["width"])*scale),oy+int((box["y"]+box["height"])*scale))
            cv2.rectangle(canvas,p1,p2,color,thick)
        label=f"{rec['identity_id']} · {len(rec['boxes'])} boxes · IoU {rec['max_pairwise_iou']:.2f}"
        cv2.putText(canvas,label,(5,246),cv2.FONT_HERSHEY_SIMPLEX,.42,(220,220,220),1,cv2.LINE_AA)
        x=(pos%cols)*cell_w+10;y=(pos//cols)*cell_h+10
        montage[y:y+250,x:x+280]=canvas
    cv2.imwrite(str(run/"ambiguous_detection_montage.png"),montage)
    quality_stats={}
    for field in ("brightness_mean","contrast_std","blur_laplacian_variance","width","height"):
        values=np.asarray([q[field] for q in quality if field in q],dtype=np.float64)
        if len(values):quality_stats[field]={"min":float(values.min()),"p05":float(np.quantile(values,.05)),
            "median":float(np.median(values)),"p95":float(np.quantile(values,.95)),"max":float(values.max())}
    warning_counts=Counter(code for q in quality for item in (q.get("warnings") or [])
        for code in ([item.get("code")] if isinstance(item,dict) else [str(item)]))
    summary={"ambiguous_samples_reviewed_with_same_production_haar":len(ambiguous),
        "montage_samples":len(selected_idx),"montage_seed":20261108,
        "overlap_pairs_iou_gt_0_5_total":sum(x["overlap_pairs_iou_gt_0_5"] for x in ambiguous),
        "ambiguous_with_overlapping_boxes":sum(x["overlap_pairs_iou_gt_0_5"]>0 for x in ambiguous),
        "successful_unambiguous_quality_sample_count":len(quality),"quality_distribution":quality_stats,
        "quality_warning_counts":dict(warning_counts),
        "ambiguous_all_excluded_from_feature_assignments":True,
        "interpretation":"Multiple Haar windows are ambiguous detections, not proof of multiple human faces or known false positives. All were excluded rather than assigning the largest box to the folder identity."}
    (run/"ambiguous_detection_review.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main(sys.argv[1])

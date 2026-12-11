"""Render backend/artifacts/results_index.json into a Markdown evaluation report. Real stored results only; anything not run says so.
Usage:  python scripts/generate_report.py [artifacts_dir] > docs/EVALUATION_REPORT.md"""
import json, sys
from pathlib import Path

art = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "backend" / "artifacts")
idx_path = art / "results_index.json"
pc = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"
print("# VeriSense evaluation report\n")
if not idx_path.is_file():
    print("**Not Evaluated Yet.** No experiment results exist. Enrol participants (3+ capture sessions each), then run training in the Model laboratory.")
    sys.exit(0)
res = sorted(json.loads(idx_path.read_text()).values(), key=lambda r: r["key"])
print("Results below are copied from the backend's stored experiment outputs. Test metrics use thresholds frozen from validation sessions.\n")
print("| Strategy | Model | Test genuine/impostor | Accuracy | Precision | Recall | F1 | FAR | FRR | EER* | AUC |\n|---|---|---|---|---|---|---|---|---|---|---|")
for r in res:
    if r["status"] != "evaluated":
        print(f"| {r.get('name', r['key'])} | {r.get('classifier','')} | Not Evaluated Yet: {r.get('reason','')} | | | | | | | | |"); continue
    t = r["test"]
    print(f"| {r['name']} | {r['classifier'].upper()} | {t['n_genuine']}/{t['n_impostor']} | {pc(t['accuracy'])} | {pc(t['precision'])} | {pc(t['recall'])} | {pc(t['f1'])} | {pc(t['far'])} | {pc(t['frr'])} | {pc(t.get('eer_informational'))} | {t['auc']:.3f} |")
print("\n*EER is computed on the test trials for information; the operating threshold was fixed on validation data.\n")
for r in res:
    if r["status"] == "evaluated":
        d = r["dataset"] if "dataset" in r else {}
        print(f"### {r['name']} ({r['classifier'].upper()})\n- Table: {r.get('table','n/a')}; participants: {d.get('n_users','n/a')}; rows train/val/test: {d.get('rows_per_partition','n/a')}")
        print(f"- Confusion matrix (test): {r['test']['confusion_matrix']}; threshold {r['test']['threshold']:.4f}")
        for w in r.get("warnings", []): print(f"- Warning: {w}")
        print()

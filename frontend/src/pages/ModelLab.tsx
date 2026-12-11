import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useCallback, useEffect, useRef, useState } from "react";
import { axisProps, C, tooltipStyle } from "../charts/theme";
import { Button, EmptyState, Meter, PageHeader, Panel, Pill, ProblemBanner, Row, Skeleton, cx, num, pct } from "../components/ui";
import { getJob, getModels, getResult, getResults, getRuns, problem, startTraining } from "../services/api";
import type { Classifier, Confusion, ExperimentResult, Job, Metrics, Problem } from "../types";

const TARGETS = [{ id: "face", label: "Face (HOG, LBP, HOG+LBP)" }, { id: "voice", label: "Voice (MFCC, ZCR, RMS)" }, { id: "fusion", label: "Face + voice early fusion" }, { id: "fingerprint", label: "Fingerprint" }];

function ConfusionGrid({ c, nG, nI }: { c: Confusion; nG: number; nI: number }) {
  const cell = (v: number, label: string, good: boolean, total: number) => (
    <div className={cx("rounded-xl p-4 text-center", good ? "bg-ok/10" : "bg-bad/10")}><p className="tabular font-display text-2xl font-semibold">{v}</p><p className="text-xs text-mute">{label}</p><p className="tabular text-xs text-mute">{total ? pct(v / total, 0) : "n/a"}</p></div>);
  return (
    <div>
      <div className="grid grid-cols-[auto_1fr_1fr] items-center gap-2 text-center text-xs text-mute">
        <span /><span>Predicted: accepted</span><span>Predicted: rejected</span>
        <span className="text-right">Genuine ({nG})</span>{cell(c.tp, "True positive", true, nG)}{cell(c.fn, "False negative (FRR)", false, nG)}
        <span className="text-right">Impostor ({nI})</span>{cell(c.fp, "False positive (FAR)", false, nI)}{cell(c.tn, "True negative", true, nI)}
      </div>
    </div>
  );
}

function MetricTable({ m, eer }: { m: Metrics; eer?: number }) {
  const ci = (x: [number, number] | null) => (x ? ` (95% CI ${pct(x[0], 0)} to ${pct(x[1], 0)})` : "");
  return (<dl>
    <Row k="Accuracy">{pct(m.accuracy)}</Row><Row k="Balanced accuracy">{pct(m.balanced_accuracy)}</Row><Row k="Precision">{pct(m.precision)}</Row><Row k="Recall">{pct(m.recall)}</Row><Row k="F1 score">{pct(m.f1)}</Row>
    <Row k="FAR (false acceptance)">{pct(m.far)}{ci(m.far_ci95)}</Row><Row k="FRR (false rejection)">{pct(m.frr)}{ci(m.frr_ci95)}</Row><Row k="EER">{eer !== undefined ? pct(eer) : "n/a"}</Row><Row k="ROC-AUC">{num(m.auc)}</Row>
  </dl>);
}

export default function ModelLab() {
  const [clfs, setClfs] = useState<Classifier[]>(["svm", "rf"]);
  const [targets, setTargets] = useState<string[]>(TARGETS.map((t) => t.id));
  const [job, setJob] = useState<Job | null>(null);
  const [prob, setProb] = useState<Problem | null>(null);
  const [results, setResults] = useState<ExperimentResult[] | null>(null);
  const [sel, setSel] = useState<ExperimentResult | null>(null);
  const [runs, setRuns] = useState<Awaited<ReturnType<typeof getRuns>>>([]);
  const [models, setModels] = useState<Awaited<ReturnType<typeof getModels>>>([]);
  const poll = useRef<number>();

  const load = useCallback(async () => { try { const [r, h, m] = await Promise.all([getResults(), getRuns(), getModels()]); setResults(r); setRuns(h); setModels(m); } catch (e) { setProb(problem(e)); } }, []);
  useEffect(() => { load(); return () => clearInterval(poll.current); }, [load]);
  const toggle = <T extends string>(arr: T[], v: T, set: (a: T[]) => void) => set(arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v]);

  const train = async () => {
    setProb(null);
    try {
      const j = await startTraining(clfs, targets); setJob(j);
      poll.current = window.setInterval(async () => { const s = await getJob(j.id); setJob(s); if (s.status === "completed" || s.status === "failed") { clearInterval(poll.current); load(); } }, 900);
    } catch (e) { setProb(problem(e)); }
  };
  const pick = async (key: string) => setSel(await getResult(key));
  const running = job?.status === "queued" || job?.status === "running";
  const t = sel?.test;

  return (
    <>
      <PageHeader title="Model laboratory">Train and evaluate every verification model. Data is split by capture session, the threshold is chosen on validation sessions and frozen, and only then are the held-out test sessions scored.</PageHeader>
      <div className="grid gap-6 lg:grid-cols-5">
        <Panel title="Run training and evaluation" className="lg:col-span-2">
          <div className="space-y-4 text-sm">
            <fieldset><legend className="mb-1.5 font-medium">Classifiers</legend>
              {(["svm", "rf"] as Classifier[]).map((c) => <label key={c} className="mr-4 inline-flex items-center gap-2"><input type="checkbox" checked={clfs.includes(c)} onChange={() => toggle(clfs, c, setClfs)} />{c === "svm" ? "SVM" : "Random Forest"}</label>)}</fieldset>
            <fieldset><legend className="mb-1.5 font-medium">What to train</legend>
              {TARGETS.map((x) => <label key={x.id} className="mb-1.5 flex items-center gap-2"><input type="checkbox" checked={targets.includes(x.id)} onChange={() => toggle(targets, x.id, setTargets)} />{x.label}</label>)}</fieldset>
            <Button onClick={train} busy={running} disabled={!clfs.length || !targets.length}>Train and evaluate</Button>
            {job && <div><div className="mb-1 flex justify-between text-xs text-mute"><span>{job.status === "failed" ? "Failed" : job.message}</span><span className="tabular">{(job.progress * 100).toFixed(0)}%</span></div><Meter value={job.progress} tone={job.status === "failed" ? "bad" : job.status === "completed" ? "ok" : "cyan"} />{job.error && <p className="mt-2 text-bad">{job.error}</p>}</div>}
            <ProblemBanner problem={prob} />
          </div>
        </Panel>
        <Panel title="Results" className="lg:col-span-3">
          {!results ? <Skeleton className="h-40" /> : results.length === 0 ? <EmptyState title="Not evaluated yet">Enrol participants, then run training. Results are listed here exactly as the backend computed them.</EmptyState> : (
            <ul className="max-h-72 divide-y divide-line/60 overflow-auto scrollbar-thin">{results.map((r) => (
              <li key={r.key}><button onClick={() => pick(r.key)} className={cx("flex w-full items-center justify-between gap-3 px-2 py-2.5 text-left text-sm hover:bg-deep", sel?.key === r.key && "bg-cyan/5")}>
                <span><span className="font-medium">{r.name}</span> <span className="text-mute">{r.classifier.toUpperCase()}</span></span>
                {r.status === "evaluated" ? <span className="tabular text-xs text-mute">FAR {pct(r.test?.far, 0)}, FRR {pct(r.test?.frr, 0)}</span> : <Pill tone={r.status === "failed" ? "bad" : "warn"}>{r.status === "failed" ? "failed" : "not evaluated"}</Pill>}</button></li>))}</ul>)}
        </Panel>
      </div>

      {sel && (
        <div className="mt-6 grid gap-6 lg:grid-cols-2">
          <Panel title={`${sel.name}, ${sel.classifier.toUpperCase()}`} aside={<Pill tone={sel.status === "evaluated" ? "ok" : "warn"}>{sel.status === "evaluated" ? "Evaluated" : "Not evaluated"}</Pill>} className="lg:col-span-2">
            {sel.status !== "evaluated" ? <p className="text-sm text-warn">{sel.reason}</p> : (
              <div className="grid gap-x-10 md:grid-cols-2">
                <dl><Row k="Modality">{sel.modality}</Row><Row k="Features">{sel.features ?? "n/a"}</Row><Row k="Table used">{sel.table ?? "n/a"}</Row><Row k="Participants">{sel.dataset?.n_users}</Row>
                  <Row k="Rows (train / val / test)">{sel.dataset ? `${sel.dataset.rows_per_partition.train} / ${sel.dataset.rows_per_partition.val} / ${sel.dataset.rows_per_partition.test}` : "n/a"}</Row>
                  {sel.training_pairs && <Row k="Training pairs">{sel.training_pairs.n_genuine} genuine, {sel.training_pairs.n_impostor} impostor</Row>}
                  <Row k="Test trials">{sel.test_trials?.n_genuine} genuine, {sel.test_trials?.n_impostor} impostor</Row><Row k="Decision threshold">{num(sel.threshold)}</Row></dl>
                <div><p className="mb-1 text-sm font-medium">Parameters</p><dl>{sel.params ? Object.entries(sel.params).map(([k, v]) => <Row key={k} k={k}>{v}</Row>) : <Row k="Policy">{sel.policy}</Row>}</dl><p className="mt-2 text-xs text-mute">{sel.threshold_source}</p></div>
              </div>)}
            {sel.warnings?.map((w) => <p key={w} className="mt-3 text-sm text-warn">{w}</p>)}
          </Panel>
          {t && sel.validation && <>
            <Panel title="Test metrics (held-out sessions)"><MetricTable m={t} eer={t.eer_informational} /><p className="mt-3 text-xs text-mute">Validation: FAR {pct(sel.validation.far)}, FRR {pct(sel.validation.frr)}, EER {pct(sel.validation.eer)}. The test EER is informational; the operating threshold was not tuned on test data.</p></Panel>
            <Panel title="Confusion matrix (test)"><ConfusionGrid c={t.confusion_matrix} nG={t.n_genuine} nI={t.n_impostor} />
              {sel.test?.rejected_at_stage && <div className="mt-4 text-sm"><p className="mb-1 font-medium">Rejected at stage</p>{Object.entries(sel.test.rejected_at_stage).map(([k, v]) => <Row key={k} k={k}>{v.genuine_rejected} genuine, {v.impostor_rejected} impostor</Row>)}</div>}</Panel>
            {t.roc && <Panel title="ROC curve (test)" className="lg:col-span-2"><div className="h-64"><ResponsiveContainer><LineChart data={t.roc.fpr.map((f, i) => ({ fpr: f, tpr: t.roc!.tpr[i] }))}>
              <CartesianGrid stroke={C.grid} /><XAxis type="number" dataKey="fpr" domain={[0, 1]} label={{ value: "False acceptance rate", position: "insideBottom", offset: -2, fill: C.mute, fontSize: 12 }} {...axisProps} /><YAxis domain={[0, 1]} label={{ value: "True positive rate", angle: -90, position: "insideLeft", fill: C.mute, fontSize: 12 }} {...axisProps} /><Tooltip {...tooltipStyle} formatter={(v: number) => v.toFixed(3)} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={C.grid} strokeDasharray="4 4" /><Line type="stepAfter" dataKey="tpr" stroke={C.cyan} strokeWidth={2} dot={false} isAnimationActive /></LineChart></ResponsiveContainer></div>
              <p className="mt-2 text-sm text-mute">AUC {num(t.roc.auc)}. Small test sets give a coarse, stair-stepped curve.</p></Panel>}
          </>}
        </div>)}

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Panel title="Trained models">{models.length === 0 ? <p className="text-sm text-mute">No models trained yet.</p> : <ul className="divide-y divide-line/60 text-sm">{models.map((m) => <li key={m.key} className="flex justify-between py-2"><span>{m.key}</span><span className="tabular text-mute">threshold {num(m.threshold)}</span></li>)}</ul>}</Panel>
        <Panel title="Training history">{runs.length === 0 ? <p className="text-sm text-mute">No runs yet.</p> : <ul className="divide-y divide-line/60 text-sm">{runs.map((r) => <li key={r.run_id} className="flex justify-between gap-3 py-2"><span>{new Date(r.created * 1000).toLocaleString()}</span><span className="text-mute">{r.n_evaluated} evaluated, {r.n_not_evaluated} not evaluated{r.n_failed ? `, ${r.n_failed} failed` : ""}</span></li>)}</ul>}</Panel>
      </div>
    </>
  );
}

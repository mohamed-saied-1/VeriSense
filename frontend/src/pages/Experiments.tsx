import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Download } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { axisProps, C, tooltipStyle } from "../charts/theme";
import { Button, EmptyState, PageHeader, Panel, Pill, ProblemBanner, Segmented, Skeleton, pct } from "../components/ui";
import { downloadResults, getCatalog, problem } from "../services/api";
import type { CatalogRow, Problem } from "../types";

export default function Experiments() {
  const [rows, setRows] = useState<CatalogRow[] | null>(null);
  const [prob, setProb] = useState<Problem | null>(null);
  const [modality, setModality] = useState("all");
  const [clf, setClf] = useState("all");
  useEffect(() => { getCatalog().then(setRows).catch((e) => setProb(problem(e))); }, []);
  const shown = useMemo(() => (rows ?? []).filter((r) => (modality === "all" || r.modality === modality) && (clf === "all" || r.classifier === clf)), [rows, modality, clf]);
  const evaluated = shown.filter((r) => r.status === "evaluated");
  const chart = evaluated.map((r) => ({ name: `${r.name} (${r.classifier.toUpperCase()})`, FAR: +((r.far ?? 0) * 100).toFixed(2), FRR: +((r.frr ?? 0) * 100).toFixed(2), EER: +((r.eer ?? 0) * 100).toFixed(2) }));

  return (
    <>
      <PageHeader title="Experiment comparison" actions={<><Button variant="ghost" icon={<Download className="h-4 w-4" />} onClick={() => downloadResults("csv")}>Export CSV</Button><Button variant="ghost" icon={<Download className="h-4 w-4" />} onClick={() => downloadResults("json")}>Export JSON</Button></>}>
        Every required verification strategy, side by side. Rows that have not been trained and evaluated say so instead of showing a number.
      </PageHeader>
      <ProblemBanner problem={prob} />
      <div className="mb-5 flex flex-wrap gap-4">
        <Segmented value={modality} onChange={setModality} options={[{ value: "all", label: "All" }, { value: "face", label: "Face" }, { value: "voice", label: "Voice" }, { value: "fingerprint", label: "Fingerprint" }, { value: "fusion", label: "Fusion" }, { value: "hierarchical", label: "Hierarchical" }]} />
        <Segmented value={clf} onChange={setClf} options={[{ value: "all", label: "Both models" }, { value: "svm", label: "SVM" }, { value: "rf", label: "Random Forest" }]} />
      </div>
      {!rows ? <Skeleton className="h-64" /> : (<>
        {chart.length > 0 && <Panel title="Error rates on held-out test sessions" className="mb-6"><div className="h-80"><ResponsiveContainer><BarChart data={chart} margin={{ bottom: 70 }}><CartesianGrid stroke={C.grid} vertical={false} /><XAxis dataKey="name" interval={0} angle={-30} textAnchor="end" height={90} {...axisProps} /><YAxis unit="%" {...axisProps} /><Tooltip {...tooltipStyle} /><Legend verticalAlign="top" />
          <Bar dataKey="FAR" fill={C.violet} radius={[4, 4, 0, 0]} /><Bar dataKey="FRR" fill={C.cyan} radius={[4, 4, 0, 0]} /><Bar dataKey="EER" fill={C.ok} radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></div></Panel>}
        {shown.length === 0 ? <EmptyState title="Nothing matches these filters" /> : (
          <Panel title="Comparison table"><div className="overflow-x-auto scrollbar-thin"><table className="w-full min-w-[44rem] text-sm">
            <thead><tr className="border-b border-line text-left text-mute">{["Strategy", "Model", "Accuracy", "Precision", "Recall", "F1", "FAR", "FRR", "EER", "AUC"].map((h) => <th key={h} className="px-2 py-2 font-medium">{h}</th>)}</tr></thead>
            <tbody>{shown.map((r) => (
              <tr key={r.key} className="border-b border-line/50">
                <td className="px-2 py-2.5 font-medium">{r.name}</td><td className="px-2 py-2.5">{r.classifier.toUpperCase()}</td>
                {r.status === "evaluated" ? <>{[r.accuracy, r.precision, r.recall, r.f1, r.far, r.frr, r.eer].map((v, i) => <td key={i} className="tabular px-2 py-2.5">{pct(v)}</td>)}<td className="tabular px-2 py-2.5">{r.auc?.toFixed(3)}</td></>
                  : <td colSpan={8} className="px-2 py-2.5"><Pill tone="warn">Not Evaluated Yet</Pill>{r.reason && <span className="ml-2 text-xs text-mute">{r.reason}</span>}</td>}
              </tr>))}</tbody></table></div></Panel>)}
        <Panel title="How to read these numbers" className="mt-6">
          <div className="grid gap-x-10 gap-y-3 text-sm leading-relaxed text-mute md:grid-cols-2">
            <p><span className="text-text">FAR</span> is the share of impostor attempts that were accepted. <span className="text-text">FRR</span> is the share of genuine attempts that were rejected. Lowering one raises the other.</p>
            <p><span className="text-text">EER</span> is the error rate where FAR and FRR are equal. It summarises a model independent of the chosen threshold.</p>
            <p>Early fusion can beat a single modality when the face and voice errors are independent. Hierarchical AND lowers FAR (an impostor must pass every stage) but raises FRR for the same reason.</p>
            <p>A small team dataset has few identities and few test trials, so differences of a few points are not reliable. Check the confidence intervals in the Model laboratory.</p>
          </div></Panel>
      </>)}
    </>
  );
}

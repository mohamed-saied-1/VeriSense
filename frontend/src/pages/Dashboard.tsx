import { Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useCountUp } from "../animations/useCountUp";
import { axisProps, C, tooltipStyle } from "../charts/theme";
import { Button, EmptyState, Pill, PageHeader, Panel, ProblemBanner, Skeleton, pct } from "../components/ui";
import { getDashboard, problem } from "../services/api";
import type { Dashboard as D, Problem } from "../types";

function Stat({ label, value, tone }: { label: string; value: number; tone?: string }) {
  const v = useCountUp(value);
  return (
    <div className="px-5 py-4">
      <p className="text-sm text-mute">{label}</p>
      <p className={`tabular mt-1 font-display text-3xl font-semibold ${tone ?? ""}`}>{v}</p>
    </div>
  );
}

export default function Dashboard() {
  const [d, setD] = useState<D | null>(null);
  const [err, setErr] = useState<Problem | null>(null);
  useEffect(() => { getDashboard().then(setD).catch((e) => setErr(problem(e))); }, []);

  if (err) return <><PageHeader title="Dashboard" /><ProblemBanner problem={err} /></>;
  if (!d) return <><PageHeader title="Dashboard" /><Skeleton className="mb-6 h-24" /><div className="grid gap-5 md:grid-cols-2"><Skeleton className="h-64" /><Skeleton className="h-64" /></div></>;

  const modality = Object.entries(d.modality_distribution).map(([name, value]) => ({ name, value }));
  const outcome = [{ name: "Accepted", value: d.successful }, { name: "Rejected", value: d.failed }];
  const exps = d.latest_experiments.map((e) => ({ name: `${e.name} (${e.classifier.toUpperCase()})`, FAR: +(e.far * 100).toFixed(2), FRR: +(e.frr * 100).toFixed(2) }));

  return (
    <>
      <PageHeader title="Dashboard" actions={<Link to="/enroll"><Button>Enrol a participant</Button></Link>}>
        Everything here is read from your local backend. Error rates only appear once a model has been trained and evaluated on held-out sessions.
      </PageHeader>

      <div className="mb-8 grid grid-cols-2 divide-x divide-y divide-line overflow-hidden rounded-2xl border border-line bg-panel/50 md:grid-cols-3 lg:grid-cols-6 lg:divide-y-0">
        <Stat label="Participants" value={d.participants} />
        <Stat label="Biometric samples" value={d.samples} />
        <Stat label="Verification attempts" value={d.verification_attempts} />
        <Stat label="Accepted" value={d.successful} tone="text-ok" />
        <Stat label="Rejected" value={d.failed} tone="text-bad" />
        <Stat label="Models trained" value={d.models.trained} tone="text-cyan" />
      </div>

      {d.participants === 0 ? (
        <EmptyState title="No participants yet" action={<Link to="/enroll"><Button>Start enrollment</Button></Link>}>
          Enrol at least two people with face, voice and fingerprint samples from three separate sessions, then train and evaluate in the Model laboratory.
        </EmptyState>
      ) : (
        <div className="grid gap-5 lg:grid-cols-5">
          <Panel title="Samples by modality" className="lg:col-span-2">
            <div className="h-56"><ResponsiveContainer><BarChart data={modality}><CartesianGrid stroke={C.grid} vertical={false} /><XAxis dataKey="name" {...axisProps} /><YAxis allowDecimals={false} {...axisProps} /><Tooltip {...tooltipStyle} />
              <Bar dataKey="value" radius={[6, 6, 0, 0]}>{modality.map((m, i) => <Cell key={m.name} fill={[C.cyan, C.violet, C.ok][i]} />)}</Bar></BarChart></ResponsiveContainer></div>
          </Panel>
          <Panel title="Verification outcomes" className="lg:col-span-3">
            {d.verification_attempts === 0 ? <p className="py-16 text-center text-sm text-mute">No verification attempts yet.</p> : (
              <div className="h-56"><ResponsiveContainer><PieChart><Pie data={outcome} dataKey="value" innerRadius={55} outerRadius={85} paddingAngle={3} stroke="none"><Cell fill={C.ok} /><Cell fill={C.bad} /></Pie><Tooltip {...tooltipStyle} /><Legend /></PieChart></ResponsiveContainer></div>)}
          </Panel>
          <Panel title="Error rates of the latest experiments" aside={<Pill tone={d.models.evaluated_experiments ? "cyan" : "mute"}>{d.models.evaluated_experiments} evaluated</Pill>} className="lg:col-span-3">
            {exps.length === 0 ? <p className="py-12 text-center text-sm text-mute">Not evaluated yet. Train models in the <Link to="/lab" className="text-cyan underline">Model laboratory</Link>.</p> : (
              <div className="h-64"><ResponsiveContainer><BarChart data={exps} layout="vertical" margin={{ left: 30 }}><CartesianGrid stroke={C.grid} horizontal={false} /><XAxis type="number" unit="%" {...axisProps} /><YAxis type="category" dataKey="name" width={170} {...axisProps} /><Tooltip {...tooltipStyle} /><Legend />
                <Bar dataKey="FAR" fill={C.violet} radius={[0, 4, 4, 0]} /><Bar dataKey="FRR" fill={C.cyan} radius={[0, 4, 4, 0]} /></BarChart></ResponsiveContainer></div>)}
          </Panel>
          <Panel title="Recent activity" className="lg:col-span-2">
            {d.recent_activity.length === 0 ? <p className="py-10 text-center text-sm text-mute">Nothing yet.</p> : (
              <ul className="divide-y divide-line/60">{d.recent_activity.map((a) => (
                <li key={a.id} className="flex items-center justify-between py-2.5 text-sm">
                  <span><span className="font-medium">{a.mode}</span> <span className="text-mute">for {a.claimed_user.slice(0, 6)}</span></span>
                  <span className="flex items-center gap-2"><span className="tabular text-xs text-mute">{a.processing_ms ? `${a.processing_ms.toFixed(0)} ms` : ""}</span><Pill tone={a.verdict ? "ok" : "bad"}>{a.verdict ? "accepted" : "rejected"}</Pill></span>
                </li>))}</ul>)}
          </Panel>
          {d.latest_experiments[0] && <p className="text-xs text-mute lg:col-span-5">Best-recorded operating point: EER {pct(Math.min(...d.latest_experiments.map((e) => e.eer)))} (informational, from held-out test sessions).</p>}
        </div>
      )}
    </>
  );
}

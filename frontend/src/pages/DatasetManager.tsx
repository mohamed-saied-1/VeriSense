import { ChevronDown, Download, Trash2 } from "lucide-react";
import { Fragment, useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Button, EmptyState, Meter, PageHeader, Panel, Pill, ProblemBanner, Skeleton, cx } from "../components/ui";
import { api, deleteParticipant, deleteSample, exportDataset, getDatasetStats, listSamples, problem } from "../services/api";
import { useApp } from "../state";
import type { DatasetStats, Modality, Problem } from "../types";

type Sample = Awaited<ReturnType<typeof listSamples>>;

export default function DatasetManager() {
  const { refresh, toast } = useApp();
  const [s, setS] = useState<DatasetStats | null>(null);
  const [prob, setProb] = useState<Problem | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [samples, setSamples] = useState<Sample>([]);
  const load = useCallback(() => getDatasetStats().then(setS).catch((e) => setProb(problem(e))), []);
  useEffect(() => { load(); }, [load]);
  const expand = async (id: string) => { if (open === id) return setOpen(null); setOpen(id); setSamples(await listSamples(id)); };
  const guard = async (fn: () => Promise<unknown>, ok: string) => { setProb(null); try { await fn(); toast(ok, "ok"); await load(); await refresh(); } catch (e) { setProb(problem(e)); } };
  const manifest = () => guard(async () => { const r = await api.get("/api/dataset/manifest", { params: { format: "csv" }, responseType: "blob" }); const a = document.createElement("a"); a.href = URL.createObjectURL(r.data); a.download = "verisense_manifest.csv"; a.click(); }, "Manifest downloaded.");

  if (!s) return <><PageHeader title="Dataset manager" /><Skeleton className="h-40" /></>;
  const t = s.suggested_targets;
  return (
    <>
      <PageHeader title="Dataset manager" actions={<><Button variant="ghost" icon={<Download className="h-4 w-4" />} onClick={manifest}>Download manifest</Button><Button variant="ghost" onClick={() => guard(async () => { const r = await exportDataset(); toast(`${r.exported_samples} templates organised into ${r.layout}`, "info"); }, "Dataset exported on the server.")}>Organise export folder</Button></>}>
        Your collected team dataset. Targets below are suggestions; session-aware testing needs at least {s.suggested_sessions} separate capture sessions per person.
      </PageHeader>
      <ProblemBanner problem={prob} />
      <div className="mb-8 grid grid-cols-2 gap-x-8 gap-y-4 md:grid-cols-5">
        {[["Participants", s.participants], ["Face samples", s.totals.face], ["Voice samples", s.totals.voice], ["Fingerprint samples", s.totals.fingerprint], ["Capture sessions", s.capture_sessions]].map(([k, v]) => (
          <div key={k as string}><p className="text-sm text-mute">{k}</p><p className="tabular font-display text-3xl font-semibold">{v}</p></div>))}
      </div>
      {s.per_participant.length === 0 ? <EmptyState title="No participants yet" action={<Link to="/enroll"><Button>Start enrollment</Button></Link>}>Collected samples, sessions and completeness will appear here.</EmptyState> : (
        <Panel title="Participants" aside={s.participants_missing_a_modality > 0 ? <Pill tone="warn">{s.participants_missing_a_modality} missing a modality</Pill> : <Pill tone="ok">All modalities present</Pill>}>
          <div className="overflow-x-auto scrollbar-thin">
            <table className="w-full min-w-[40rem] text-sm">
              <thead><tr className="border-b border-line text-left text-mute"><th className="py-2 pr-3 font-medium">Name</th>{(["face", "voice", "fingerprint"] as Modality[]).map((m) => <th key={m} className="px-3 py-2 font-medium capitalize">{m} <span className="text-xs">/ {t[m]}</span></th>)}<th className="px-3 py-2 font-medium">Sessions</th><th className="px-3 py-2 font-medium">Completeness</th><th /></tr></thead>
              <tbody>{s.per_participant.map((p) => (
                <Fragment key={p.participant_id}>
                  <tr className="border-b border-line/60">
                    <td className="py-3 pr-3 font-medium"><button className="flex items-center gap-1.5" onClick={() => expand(p.participant_id)} aria-expanded={open === p.participant_id}><ChevronDown className={cx("h-4 w-4 transition-transform", open === p.participant_id && "rotate-180")} />{p.display_name}</button></td>
                    {(["face", "voice", "fingerprint"] as Modality[]).map((m) => <td key={m} className={cx("tabular px-3 py-3", p.counts[m] === 0 && "text-warn")}>{p.counts[m]}</td>)}
                    <td className="tabular px-3 py-3">{p.sessions}</td>
                    <td className="w-40 px-3 py-3"><Meter value={p.completeness} tone={p.completeness >= 1 ? "ok" : "cyan"} /></td>
                    <td className="py-3 text-right"><button aria-label={`Delete ${p.display_name} and all their data`} className="rounded-lg p-2 text-mute hover:bg-bad/10 hover:text-bad" onClick={() => { if (confirm(`Delete ${p.display_name} and every stored sample? This cannot be undone.`)) guard(() => deleteParticipant(p.participant_id), "Participant and samples deleted."); }}><Trash2 className="h-4 w-4" /></button></td>
                  </tr>
                  {open === p.participant_id && <tr><td colSpan={7} className="bg-deep/50 px-4 py-3">
                    {samples.length === 0 ? <p className="text-sm text-mute">No samples.</p> : <ul className="grid gap-1.5 sm:grid-cols-2 lg:grid-cols-3">{samples.map((x) => (
                      <li key={x.sample_id} className="flex items-center justify-between rounded-lg border border-line px-3 py-1.5 text-xs"><span><span className="capitalize">{x.modality}</span> in {x.session_label}</span>
                        <button aria-label="Delete sample" className="text-mute hover:text-bad" onClick={() => guard(() => deleteSample(x.sample_id).then(async () => setSamples(await listSamples(p.participant_id))), "Sample deleted.")}><Trash2 className="h-3.5 w-3.5" /></button></li>))}</ul>}
                  </td></tr>}
                </Fragment>))}</tbody>
            </table>
          </div>
          <div className="mt-5 grid gap-3 text-sm text-mute md:grid-cols-3">
            {(["face", "voice", "fingerprint"] as Modality[]).map((m) => <p key={m}><span className="capitalize text-text">{m} quality</span>: {s.quality[m]?.mean != null ? `mean ${s.quality[m].metric.replace(/_/g, " ")} ${s.quality[m].mean!.toFixed(2)} over ${s.quality[m].n} samples` : "no samples"}</p>)}
          </div>
        </Panel>)}
    </>
  );
}

import { Camera, Mic, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { Button, Field, PageHeader, Panel, Pill, ProblemBanner, Row, Segmented, inputCls } from "../components/ui";
import { getModels, getSettings, problem, putSettings, updatePolicy } from "../services/api";
import { useApp } from "../state";
import type { Problem, Settings } from "../types";

const COMMANDS = ["DASHBOARD", "REPORTS", "HELP", "LOCK"];

export default function SettingsPrivacy() {
  const { participants, refresh, toast } = useApp();
  const [s, setS] = useState<Settings | null>(null);
  const [admin, setAdmin] = useState(sessionStorage.getItem("vs_admin") ?? "");
  const [models, setModels] = useState<Awaited<ReturnType<typeof getModels>>>([]);
  const [thr, setThr] = useState<Record<string, string>>({});
  const [prob, setProb] = useState<Problem | null>(null);
  const [dev, setDev] = useState<{ cam?: string; mic?: string }>({});
  const [who, setWho] = useState("");
  const load = () => Promise.all([getSettings(), getModels()]).then(([a, b]) => { setS(a); setModels(b); setThr(Object.fromEntries(Object.entries(a.threshold_overrides).map(([k, v]) => [k, String(v)]))); }).catch((e) => setProb(problem(e)));
  useEffect(() => { load(); }, []);
  const save = async (body: Parameters<typeof putSettings>[0], ok = "Saved.") => { setProb(null); try { setS(await putSettings(body)); toast(ok, "ok"); } catch (e) { setProb(problem(e)); } };
  const person = participants.find((p) => p.id === who);
  const test = async (kind: "cam" | "mic") => {
    try { const st = await navigator.mediaDevices.getUserMedia(kind === "cam" ? { video: true } : { audio: true }); st.getTracks().forEach((t) => t.stop()); setDev((d) => ({ ...d, [kind]: "Working" })); }
    catch (e) { setDev((d) => ({ ...d, [kind]: e instanceof DOMException && e.name === "NotAllowedError" ? "Blocked: allow it in the address bar" : "Not available on this device" })); }
  };
  const setPolicy = (body: Parameters<typeof updatePolicy>[1], ok: string) => updatePolicy(who, body).then(() => { refresh(); toast(ok, "ok"); }).catch((e) => setProb(problem(e)));

  return (
    <>
      <PageHeader title="Settings and privacy">Biometric data stays on this computer. Actions that delete data, change thresholds or change permissions need the administrator token.</PageHeader>
      <ProblemBanner problem={prob} />
      <div className="grid gap-6 lg:grid-cols-2">
        <Panel title="Administrator access"><div className="space-y-3"><Field label="Administrator token" hint="Set VERISENSE_ADMIN_TOKEN when starting the backend. It is kept for this browser tab only."><input type="password" className={inputCls} value={admin} onChange={(e) => setAdmin(e.target.value)} autoComplete="off" /></Field>
          <Button variant="ghost" onClick={() => { sessionStorage.setItem("vs_admin", admin); toast("Token stored for this tab.", "info"); }}>Use this token</Button></div></Panel>
        <Panel title="Local processing" aside={<Pill tone="ok"><ShieldCheck className="h-3.5 w-3.5" />Local only</Pill>}>
          {!s ? <p className="text-sm text-mute">Loading…</p> : (<dl><Row k="Where processing happens">This computer</Row><Row k="Upload limit">{s.max_upload_mb} MB per file</Row><Row k="Raw sample retention">{s.retain_raw_samples ? "Raw files kept" : "Feature templates only"}</Row></dl>)}
          {s && <label className="mt-3 flex items-center gap-2 text-sm"><input type="checkbox" checked={s.retain_raw_samples} onChange={(e) => save({ retain_raw_samples: e.target.checked }, "Retention updated.")} />Keep raw files in addition to feature templates (applies to new samples)</label>}
        </Panel>
        <Panel title="Verification policy">{s && (<div className="space-y-4">
          <Field label="Which verification can start a voice-command session"><Segmented value={s.command_auth_policy} onChange={(v) => save({ command_auth_policy: v }, "Policy updated.")} options={[{ value: "hierarchical", label: "Hierarchical" }, { value: "fusion", label: "Early fusion" }, { value: "either", label: "Either" }]} /></Field>
          <Field label="Session lifetime (seconds)"><input type="number" min={30} max={3600} className={inputCls} defaultValue={s.session_ttl_seconds} onBlur={(e) => save({ session_ttl_seconds: Number(e.target.value) }, "Session lifetime updated.")} /></Field></div>)}</Panel>
        <Panel title="Device permissions"><div className="space-y-3 text-sm">
          <div className="flex items-center justify-between"><span className="flex items-center gap-2"><Camera className="h-4 w-4" />Camera {dev.cam && <span className="text-mute">: {dev.cam}</span>}</span><Button variant="ghost" onClick={() => test("cam")}>Test camera</Button></div>
          <div className="flex items-center justify-between"><span className="flex items-center gap-2"><Mic className="h-4 w-4" />Microphone {dev.mic && <span className="text-mute">: {dev.mic}</span>}</span><Button variant="ghost" onClick={() => test("mic")}>Test microphone</Button></div>
          <p className="text-mute">Without a camera or microphone, every page offers a file upload instead.</p></div></Panel>
        <Panel title="Who may run which commands" className="lg:col-span-2">
          {participants.length === 0 ? <p className="text-sm text-mute">No participants yet.</p> : (<div className="space-y-4">
            <Field label="Participant"><select className={inputCls} value={who} onChange={(e) => setWho(e.target.value)}><option value="">Choose a participant</option>{participants.map((p) => <option key={p.id} value={p.id}>{p.display_name}</option>)}</select></Field>
            {person && (<><div className="flex flex-wrap gap-4">{COMMANDS.map((c) => <label key={c} className="flex items-center gap-2 text-sm"><input type="checkbox" checked={person.permissions.includes(c)} onChange={(e) => setPolicy({ permissions: e.target.checked ? [...person.permissions, c] : person.permissions.filter((x) => x !== c) }, "Permissions updated.")} />{c.charAt(0) + c.slice(1).toLowerCase()}</label>)}</div>
              <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={person.fingerprint_required} onChange={(e) => setPolicy({ fingerprint_required: e.target.checked }, "Verification policy updated.")} />Require fingerprint as a third stage in hierarchical verification</label></>)}</div>)}
        </Panel>
        <Panel title="Decision thresholds" className="lg:col-span-2">
          {models.length === 0 ? <p className="text-sm text-mute">Thresholds appear once models are trained. The default for each model is the validation EER point.</p> : (
            <div className="space-y-2">{models.map((m) => (<div key={m.key} className="flex items-center gap-3 text-sm"><span className="w-56 truncate">{m.key}</span><span className="tabular w-28 text-mute">default {m.threshold?.toFixed(3)}</span>
              <input aria-label={`Override for ${m.key}`} className={`${inputCls} max-w-[8rem]`} placeholder="override" value={thr[m.key] ?? ""} onChange={(e) => setThr({ ...thr, [m.key]: e.target.value })} /></div>))}
              <Button variant="ghost" onClick={() => save({ threshold_overrides: Object.fromEntries(Object.entries(thr).filter(([, v]) => v !== "" && !Number.isNaN(Number(v))).map(([k, v]) => [k, Number(v)])) }, "Thresholds saved.")}>Save thresholds</Button>
              <p className="text-xs text-mute">Overrides trade false acceptances against false rejections. Changing them after seeing test results invalidates the reported test metrics.</p></div>)}
        </Panel>
        <Panel title="Limitations of this prototype" className="lg:col-span-2"><ul className="list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-mute">{(s?.limitations ?? []).map((l) => <li key={l}>{l}</li>)}<li>Browser microphones and cameras vary in quality, which shifts scores between sessions.</li><li>Fingerprint input depends on the scanner; images from different devices may need retraining.</li></ul></Panel>
      </div>
    </>
  );
}

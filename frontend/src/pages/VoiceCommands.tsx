import { motion } from "framer-motion";
import { Lock, ShieldAlert, ShieldCheck } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { VoiceCapture } from "../components/Capture";
import { Button, Field, Meter, PageHeader, Panel, Pill, ProblemBanner, Row, Segmented, inputCls, pct } from "../components/ui";
import { useRun } from "../hooks/useRun";
import { addCommandSample, commandStatus, executeCommand, problem, trainCommands } from "../services/api";
import { useApp } from "../state";
import type { CommandOutcome, Problem } from "../types";

const COMMANDS = ["DASHBOARD", "REPORTS", "HELP", "LOCK"] as const;
type Cmd = (typeof COMMANDS)[number];
type Status = Awaited<ReturnType<typeof commandStatus>>;

function useCountdown(iso?: string) {
  const [left, setLeft] = useState(0);
  useEffect(() => { if (!iso) { setLeft(0); return; } const t = () => setLeft(Math.max(0, Math.round((new Date(iso).getTime() - Date.now()) / 1000))); t(); const i = setInterval(t, 1000); return () => clearInterval(i); }, [iso]);
  return left;
}

export default function VoiceCommands() {
  const { grant, setGrant, participants, toast } = useApp();
  const user = participants.find((p) => p.id === grant?.participantId);
  const left = useCountdown(grant?.expiresAt);
  const [blob, setBlob] = useState<Blob | null>(null);
  const [tok, setTok] = useState("");
  const [status, setStatus] = useState<Status | null>(null);
  const [label, setLabel] = useState<Cmd>("DASHBOARD");
  const [sample, setSample] = useState<Blob | null>(null);
  const [key, setKey] = useState(0);
  const [prob2, setProb2] = useState<Problem | null>(null);
  const [busy2, setBusy2] = useState(false);
  const exec = useRun<CommandOutcome>();
  const token = grant?.token || tok.trim();
  const refreshStatus = useCallback(() => commandStatus().then(setStatus).catch(() => undefined), []);
  useEffect(() => { refreshStatus(); }, [refreshStatus]);
  useEffect(() => { if (grant && left === 0 && new Date(grant.expiresAt).getTime() < Date.now()) setGrant(null); }, [left, grant, setGrant]);

  const addSample = async () => { if (!sample) return; setBusy2(true); setProb2(null); try { await addCommandSample(label, sample); setSample(null); setKey((k) => k + 1); await refreshStatus(); toast(`${label} recording added.`, "ok"); } catch (e) { setProb2(problem(e)); } finally { setBusy2(false); } };
  const train = async () => { setBusy2(true); setProb2(null); try { const r = await trainCommands(); await refreshStatus(); toast(`Command model trained (${pct(r.cv_accuracy, 0)} cross-validated).`, "ok"); } catch (e) { setProb2(problem(e)); } finally { setBusy2(false); } };
  const say = async () => {
    const r = await exec.run(() => executeCommand(blob!, token));
    if (r?.recognized === "LOCK" && r.executed) setGrant(null);
  };
  const r = exec.res;
  const locked = exec.prob?.status === 401;

  return (
    <>
      <PageHeader title="Voice command center">Commands run only inside a verified session. The spoken word is recognised, checked against the signed-in person’s permissions, and mapped to a fixed in-app action. Nothing is ever sent to the operating system.</PageHeader>
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-3">
          <Panel title="Speak a command" aside={status && <Pill tone={status.trained ? "ok" : "warn"}>{status.trained ? "Model trained" : "Model not trained"}</Pill>}>
            <VoiceCapture onChange={setBlob} maxSeconds={4} />
            <div className="mt-4"><Button onClick={say} busy={exec.busy} disabled={!blob || !token}>Run command</Button>{!token && <span className="ml-3 text-sm text-mute">Verify first, or paste a session token.</span>}</div>
            <div className="mt-4"><ProblemBanner problem={exec.prob} /></div>
          </Panel>
          {r && (
            <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
              <Panel title="Outcome" aside={<Pill tone={r.outcome === "executed" ? "ok" : r.outcome === "denied" ? "bad" : "warn"}>{r.outcome.replace("_", " ")}</Pill>}>
                <div className="flex items-start gap-4">
                  {r.outcome === "executed" ? <ShieldCheck className="h-8 w-8 shrink-0 text-ok" /> : r.outcome === "denied" ? <Lock className="h-8 w-8 shrink-0 text-bad" /> : <ShieldAlert className="h-8 w-8 shrink-0 text-warn" />}
                  <div className="min-w-0 flex-1">
                    <p className="font-display text-2xl font-semibold">{r.recognized ?? "Not recognised"}</p>
                    <p className="mt-1 text-sm text-mute">{r.reason}</p>
                    <div className="mt-3"><div className="mb-1 flex justify-between text-xs text-mute"><span>Recognition confidence</span><span className="tabular">{pct(r.confidence, 0)}</span></div><Meter value={r.confidence} threshold={0.5} tone={r.recognized ? "cyan" : "bad"} /></div>
                  </div>
                </div>
                <dl className="mt-4"><Row k="Signed in as">{r.user.display_name}</Row><Row k="Permission">{r.permitted === null ? "Not checked" : r.permitted ? "Allowed" : "Denied"}</Row><Row k="Executed">{r.executed ? "Yes" : "No"}</Row></dl>
                {r.result && <pre className="mt-3 max-h-40 overflow-auto rounded-lg bg-ink p-3 text-xs text-mute scrollbar-thin">{JSON.stringify(r.result, null, 2)}</pre>}
              </Panel>
            </motion.div>)}
        </div>
        <div className="space-y-5 lg:col-span-2">
          <Panel title="Verified session">
            {grant ? (<dl><Row k="Person">{user?.display_name ?? grant.participantId.slice(0, 6)}</Row><Row k="Verified by">{grant.method}</Row><Row k="Expires in"><span className={left < 30 ? "text-warn" : ""}>{Math.floor(left / 60)}:{String(left % 60).padStart(2, "0")}</span></Row>
              <Row k="Allowed commands">{user ? (user.permissions.join(", ") || "none") : "unknown"}</Row></dl>)
              : <div className="space-y-3 text-sm text-mute"><p>{locked ? "The session ended or expired. " : "No active session. "}Complete <Link to="/hierarchical" className="text-cyan underline">hierarchical verification</Link> to start one.</p>
                <Field label="Or paste a session token"><input className={inputCls} value={tok} onChange={(e) => setTok(e.target.value)} placeholder="Session token" autoComplete="off" /></Field></div>}
          </Panel>
          <Panel title="Command vocabulary">
            <div className="space-y-4">
              <Field label="Command to record"><Segmented value={label} onChange={setLabel} options={COMMANDS.map((c) => ({ value: c, label: c.charAt(0) + c.slice(1).toLowerCase() }))} /></Field>
              <div key={key}><VoiceCapture onChange={setSample} maxSeconds={3} /></div>
              <div className="flex flex-wrap gap-2"><Button variant="ghost" onClick={addSample} busy={busy2} disabled={!sample}>Add recording</Button><Button onClick={train} busy={busy2}>Train command model</Button></div>
              <ProblemBanner problem={prob2} />
              <dl>{COMMANDS.map((c) => <Row key={c} k={c.charAt(0) + c.slice(1).toLowerCase()}>{status?.samples_per_command[c] ?? 0} recordings</Row>)}</dl>
              <p className="text-xs text-mute">Record at least 3 per command; 10 or more works better. {status?.model && `Last training: ${pct(status.model.cv_accuracy, 0)} cross-validated. ${status.model.cv_note}`}</p>
            </div>
          </Panel>
        </div>
      </div>
    </>
  );
}

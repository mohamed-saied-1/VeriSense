import { motion } from "framer-motion";
import { Check, Plus } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { FaceCapture, FingerprintCapture, VoiceCapture } from "../components/Capture";
import { Button, Field, Meter, PageHeader, Panel, Pill, ProblemBanner, cx, inputCls } from "../components/ui";
import { createParticipant, enrollmentStatus, newSession, problem, uploadSample } from "../services/api";
import { useApp } from "../state";
import type { Modality, Problem } from "../types";

const STEPS = ["Profile", "Face", "Voice", "Fingerprint", "Quality check", "Confirm"];
const VOICE_PROMPT = "My voice is my passport, verify me.";   // one fixed prompt keeps phonetic content constant across sessions
const HINTS: Record<Modality, string> = {
  face: "Vary lighting, expression and head angle between captures. Suggested: 20 to 30 photos across at least three sessions.",
  voice: "Read the same sentence each time in a quiet room. Suggested: 15 to 20 recordings across at least three sessions.",
  fingerprint: "Upload several scans of the same finger. Suggested: 5 or more per session, when a compatible scanner is available.",
};

interface Status { modalities: Record<Modality, { count: number; suggested_target: number; progress: number }>; sessions: number; suggested_sessions: number; missing_modalities: Modality[]; completeness: number; ready_for_evaluation: boolean; note: string }

export default function Enrollment() {
  const { participants, refresh, selectedId, setSelectedId, toast } = useApp();
  const [step, setStep] = useState(0);
  const [name, setName] = useState("");
  const [consent, setConsent] = useState(false);
  const [session, setSession] = useState<{ id: number; label: string } | null>(null);
  const [blob, setBlob] = useState<Blob | null>(null);
  const [busy, setBusy] = useState(false);
  const [prob, setProb] = useState<Problem | null>(null);
  const [saved, setSaved] = useState<Record<Modality, number>>({ face: 0, voice: 0, fingerprint: 0 });
  const [resetKey, setResetKey] = useState(0);
  const [status, setStatus] = useState<Status | null>(null);
  const person = participants.find((p) => p.id === selectedId);

  useEffect(() => { if (step === 4 && selectedId) enrollmentStatus(selectedId).then(setStatus).catch((e) => setProb(problem(e))); }, [step, selectedId]);

  const create = async () => {
    setBusy(true); setProb(null);
    try { const p = await createParticipant(name, consent); await refresh(); setSelectedId(p.id); setSession(null); setSaved({ face: 0, voice: 0, fingerprint: 0 }); toast(`${p.display_name} enrolled with consent recorded.`, "ok"); setStep(1); }
    catch (e) { setProb(problem(e)); } finally { setBusy(false); }
  };
  const startSession = async () => { const s = await newSession(selectedId); setSession({ id: s.session_id, label: s.label }); toast(`Capture session ${s.label} started.`, "info"); return s; };
  const save = async (m: Modality) => {
    if (!blob) return;
    setBusy(true); setProb(null);
    try {
      let sid = session?.id;
      if (!sid) sid = (await startSession()).session_id;
      const r = await uploadSample(selectedId, m, blob, sid);
      setSaved((c) => ({ ...c, [m]: c[m] + 1 })); setBlob(null); setResetKey((k) => k + 1); await refresh();
      toast(`${m} sample saved in session ${r.session_label}.`, "ok");
    } catch (e) { setProb(problem(e)); } finally { setBusy(false); }
  };

  const capture = (m: Modality) => (
    <div className="grid gap-6 lg:grid-cols-5">
      <div className="lg:col-span-3" key={`${m}-${resetKey}`}>
        {m === "face" && <FaceCapture onChange={setBlob} />}
        {m === "voice" && <VoiceCapture onChange={setBlob} prompt={VOICE_PROMPT} />}
        {m === "fingerprint" && <FingerprintCapture onChange={setBlob} />}
      </div>
      <div className="space-y-4 lg:col-span-2">
        <p className="text-sm leading-relaxed text-mute">{HINTS[m]}</p>
        <div className="flex items-center gap-2 text-sm">
          <Pill tone={session ? "cyan" : "mute"}>{session ? `Session ${session.label}` : "No session started"}</Pill>
          <Button variant="ghost" icon={<Plus className="h-4 w-4" />} onClick={() => startSession().catch((e) => setProb(problem(e)))}>New session</Button>
        </div>
        <p className="text-xs text-mute">Start a new session when lighting, place or time changes. Sessions are kept apart when the data is split for testing.</p>
        <Button onClick={() => save(m)} disabled={!blob} busy={busy}>Save {m} sample</Button>
        <p className="text-sm">Saved in this visit: <span className="tabular font-semibold">{saved[m]}</span></p>
        <ProblemBanner problem={prob} />
      </div>
    </div>
  );

  return (
    <>
      <PageHeader title="Identity enrollment">Each person gives explicit consent, then adds face, voice and fingerprint samples across several capture sessions. Samples are processed on this computer and only feature templates are kept by default.</PageHeader>
      <ol className="mb-8 flex flex-wrap gap-2" aria-label="Enrollment steps">
        {STEPS.map((s, i) => (
          <li key={s}>
            <button disabled={i > 0 && !selectedId} onClick={() => { setStep(i); setBlob(null); setProb(null); }}
              className={cx("flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-sm font-medium transition-colors disabled:opacity-40", i === step ? "border-cyan bg-cyan/10 text-cyan" : i < step ? "border-ok/40 text-ok" : "border-line text-mute")}>
              {i < step ? <Check className="h-3.5 w-3.5" /> : <span className="tabular text-xs">{i + 1}</span>}{s}
            </button>
          </li>))}
      </ol>
      <motion.div key={step} initial={{ opacity: 0, x: 10 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.2 }}>
        {step === 0 && (
          <div className="grid gap-6 lg:grid-cols-2">
            <Panel title="New participant">
              <div className="space-y-4">
                <Field label="Name or pseudonym" hint="A pseudonym is fine; no biometric file is ever sent outside this computer."><input className={inputCls} value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Member A" maxLength={80} /></Field>
                <label className="flex items-start gap-3 rounded-lg border border-line bg-deep p-3 text-sm">
                  <input type="checkbox" className="mt-1" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
                  <span>I consent to my face, voice and fingerprint data being collected and processed locally for this academic project. I understand it can be deleted at any time.</span>
                </label>
                <ProblemBanner problem={prob} />
                <Button onClick={create} busy={busy} disabled={!name.trim() || !consent}>Create participant</Button>
              </div>
            </Panel>
            <Panel title="Add more sessions for someone already enrolled">
              {participants.length === 0 ? <p className="text-sm text-mute">No participants yet.</p> : (
                <div className="space-y-4">
                  <Field label="Participant"><select className={inputCls} value={selectedId} onChange={(e) => { setSelectedId(e.target.value); setSession(null); }}>
                    <option value="">Choose a participant</option>{participants.map((p) => <option key={p.id} value={p.id}>{p.display_name}</option>)}</select></Field>
                  {person && <p className="text-sm text-mute">{person.sample_counts.face} face, {person.sample_counts.voice} voice, {person.sample_counts.fingerprint} fingerprint samples in {person.sessions} session{person.sessions === 1 ? "" : "s"}.</p>}
                  <Button variant="ghost" disabled={!selectedId} onClick={() => setStep(1)}>Continue with this participant</Button>
                </div>)}
            </Panel>
          </div>)}
        {step === 1 && <Panel title="Face samples">{capture("face")}</Panel>}
        {step === 2 && <Panel title="Voice samples">{capture("voice")}</Panel>}
        {step === 3 && <Panel title="Fingerprint samples">{capture("fingerprint")}</Panel>}
        {step === 4 && (
          <Panel title="Data quality and completeness">
            {!status ? <p className="text-sm text-mute">Loading status…</p> : (
              <div className="space-y-5">
                {(Object.keys(status.modalities) as Modality[]).map((m) => (
                  <div key={m}><div className="mb-1.5 flex justify-between text-sm"><span className="font-medium capitalize">{m}</span><span className="tabular text-mute">{status.modalities[m].count} of {status.modalities[m].suggested_target} suggested</span></div><Meter value={status.modalities[m].progress} tone={status.modalities[m].count ? "cyan" : "bad"} /></div>))}
                <div><div className="mb-1.5 flex justify-between text-sm"><span className="font-medium">Capture sessions</span><span className="tabular text-mute">{status.sessions} of {status.suggested_sessions} suggested</span></div><Meter value={Math.min(1, status.sessions / status.suggested_sessions)} tone={status.sessions >= status.suggested_sessions ? "ok" : "bad"} /></div>
                {status.missing_modalities.length > 0 && <p className="text-sm text-warn">Missing: {status.missing_modalities.join(", ")}. Verification for those modalities needs enrolled samples.</p>}
                <p className="text-sm text-mute">{status.note}</p>
                <Pill tone={status.ready_for_evaluation ? "ok" : "warn"}>{status.ready_for_evaluation ? "Ready for session-aware evaluation" : "Needs more sessions or modalities for evaluation"}</Pill>
              </div>)}
            <ProblemBanner problem={prob} />
          </Panel>)}
        {step === 5 && (
          <Panel title="Enrollment summary">
            <p className="text-sm leading-relaxed text-mute"><span className="font-semibold text-text">{person?.display_name}</span> has {person?.sample_counts.face ?? 0} face, {person?.sample_counts.voice ?? 0} voice and {person?.sample_counts.fingerprint ?? 0} fingerprint samples. Rejected samples (no face, noisy audio, unclear ridges) were never stored.</p>
            <div className="mt-5 flex flex-wrap gap-2"><Link to="/dataset"><Button variant="ghost">Review the dataset</Button></Link><Link to="/lab"><Button>Train and evaluate models</Button></Link><Button variant="ghost" onClick={() => { setStep(0); setName(""); setConsent(false); }}>Enrol another person</Button></div>
          </Panel>)}
      </motion.div>
      <div className="mt-6 flex justify-between"><Button variant="ghost" disabled={step === 0} onClick={() => { setStep(step - 1); setBlob(null); }}>Back</Button><Button variant="ghost" disabled={step === STEPS.length - 1 || !selectedId} onClick={() => { setStep(step + 1); setBlob(null); }}>Next</Button></div>
    </>
  );
}

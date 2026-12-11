import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { FaceCapture, FingerprintCapture, VoiceCapture } from "../components/Capture";
import { ParticipantPicker } from "../components/ParticipantPicker";
import { Button, CLASSIFIER_OPTIONS, Field, Meter, PageHeader, Panel, Pill, ProblemBanner, Ring, Segmented, StatusIcon, cx, num } from "../components/ui";
import { useRun } from "../hooks/useRun";
import { verifyHierarchical } from "../services/api";
import { useApp } from "../state";
import type { Classifier, Stage, StageStatus, VerifyResult } from "../types";

const LABEL: Record<string, string> = { face: "Face", voice: "Voice", fingerprint: "Fingerprint" };
const WORD: Record<StageStatus, string> = { pending: "Waiting", processing: "Checking", passed: "Passed", failed: "Failed", skipped: "Skipped" };

export default function Hierarchical() {
  const { participants, selectedId, setGrant, refresh } = useApp();
  const person = participants.find((p) => p.id === selectedId);
  const needFp = !!person?.fingerprint_required;
  const [face, setFace] = useState<Blob | null>(null);
  const [voice, setVoice] = useState<Blob | null>(null);
  const [fp, setFp] = useState<Blob | null>(null);
  const [clf, setClf] = useState<Classifier>("svm");
  const { busy, res, prob, run } = useRun<VerifyResult>();
  const required = needFp ? ["face", "voice", "fingerprint"] : ["face", "voice"];
  const [shown, setShown] = useState<Record<string, StageStatus>>({});
  const [final, setFinal] = useState(false);
  const timers = useRef<number[]>([]);

  // Reveal the stages one after another so the sequential policy is visible; instant when reduced motion is preferred.
  useEffect(() => {
    timers.current.forEach(clearTimeout); timers.current = []; setFinal(false);
    if (busy) { setShown({ [required[0]]: "processing" }); return; }
    if (!res) { setShown({}); return; }
    const instant = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const order = res.stages.filter((s) => required.includes(s.stage) || s.status !== "skipped");
    order.forEach((s, i) => {
      const t = window.setTimeout(() => {
        setShown((m) => ({ ...m, [s.stage]: s.status, ...(order[i + 1] && s.status === "passed" ? { [order[i + 1].stage]: "processing" } : {}) }));
        if (i === order.length - 1) setFinal(true);
      }, instant ? 0 : 650 * (i + 1));
      timers.current.push(t);
    });
    return () => timers.current.forEach(clearTimeout);
    // eslint-disable-next-line
  }, [busy, res]);

  const submit = () => run(async () => {
    const r = await verifyHierarchical(selectedId, clf, { face, voice, fingerprint: needFp ? fp : null });
    if (r.session) setGrant({ token: r.session.token, expiresAt: r.session.expires_at, participantId: selectedId, method: r.session.method });
    refresh(); return r;
  });
  const byName = (n: string): Stage | undefined => res?.stages.find((s) => s.stage === n);
  const passed = res ? res.stages.filter((s) => s.status === "passed").length : 0;

  return (
    <>
      <PageHeader title="Hierarchical verification">Each required check runs in order and every one must pass. Failing the face check rejects immediately; the later checks are not evaluated. This is sequential decision-making, different from early fusion.</PageHeader>
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-3">
          <Panel title="Stage 1: face"><FaceCapture onChange={setFace} status={shown.face === "passed" ? "passed" : shown.face === "failed" ? "failed" : busy ? "scanning" : "idle"} /></Panel>
          <Panel title="Stage 2: voice"><VoiceCapture onChange={setVoice} prompt="My voice is my passport, verify me." /></Panel>
          {needFp ? <Panel title="Stage 3: fingerprint"><FingerprintCapture onChange={setFp} status={shown.fingerprint === "passed" ? "passed" : shown.fingerprint === "failed" ? "failed" : "idle"} /></Panel>
            : <p className="text-sm text-mute">Fingerprint is not required for this participant. An administrator can require it in <Link to="/settings" className="text-cyan underline">Settings</Link>.</p>}
        </div>
        <div className="space-y-5 lg:col-span-2">
          <Panel title="Claim"><div className="space-y-4"><ParticipantPicker /><Field label="Classifier"><Segmented value={clf} onChange={setClf} options={CLASSIFIER_OPTIONS} /></Field>
            <Button busy={busy} disabled={!selectedId || !face || !voice || (needFp && !fp)} onClick={submit}>Run verification</Button></div></Panel>
          <ProblemBanner problem={prob} />
          <Panel title="Pipeline" aside={<Pill tone="mute">Policy: all required stages</Pill>}>
            <ol className="space-y-3">
              {required.map((name) => {
                const st: StageStatus = shown[name] ?? "pending"; const s = byName(name);
                return (
                  <motion.li key={name} layout className={cx("rounded-xl border p-3.5 transition-colors", st === "passed" ? "border-ok/40 bg-ok/5" : st === "failed" ? "border-bad/40 bg-bad/5" : st === "processing" ? "border-cyan/50 bg-cyan/5" : "border-line")}>
                    <div className="flex items-center justify-between"><span className="flex items-center gap-2.5 font-medium"><StatusIcon status={st} />{LABEL[name]}</span><span className="text-sm text-mute">{WORD[st]}</span></div>
                    <AnimatePresence>{s && (st === "passed" || st === "failed") && (
                      <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} className="mt-3 space-y-2 overflow-hidden">
                        {s.score !== null && <><Meter value={s.score} threshold={s.threshold} tone={st === "passed" ? "ok" : "bad"} /><p className="tabular text-xs text-mute">Score {num(s.score)} against threshold {num(s.threshold)}</p></>}
                        <p className="text-xs leading-relaxed text-mute">{s.explanation}</p></motion.div>)}</AnimatePresence>
                  </motion.li>);
              })}
              {res && res.stages.filter((s) => s.status === "skipped" && required.includes(s.stage) && final).map((s) => <li key={s.stage} className="text-xs text-mute">{LABEL[s.stage]}: skipped, {s.reasons.includes("earlier_stage_failed") ? "an earlier stage had already failed." : "not required."}</li>)}
            </ol>
          </Panel>
          <AnimatePresence>
            {res && final && (
              <motion.div initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }}>
                <Panel title="Final decision" aside={<Pill tone={res.accepted ? "ok" : "bad"}>{res.verdict}</Pill>}>
                  <div className="flex items-center gap-5">
                    <Ring value={required.length ? passed / required.length : 0} tone={res.accepted ? "ok" : "bad"} label={`${passed}/${required.length}`} sub="passed" size={110} />
                    <div><p className="font-display text-lg font-semibold">{res.accepted ? "Access authorised" : "Access denied"}</p><p className="mt-1 text-sm text-mute">{res.explanation}</p>
                      {res.session && <p className="mt-2 text-sm text-ok">A short-lived session was issued. <Link to="/commands" className="underline">Use voice commands</Link></p>}</div>
                  </div>
                </Panel>
              </motion.div>)}
          </AnimatePresence>
        </div>
      </div>
    </>
  );
}

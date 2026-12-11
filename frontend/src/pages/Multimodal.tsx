import { motion } from "framer-motion";
import { ArrowRight, Merge, ScanFace, Mic, Brain, ShieldCheck } from "lucide-react";
import { useState, type ReactNode } from "react";
import { FaceCapture, VoiceCapture } from "../components/Capture";
import { ParticipantPicker } from "../components/ParticipantPicker";
import { VerdictPanel } from "../components/Verdict";
import { Button, CLASSIFIER_OPTIONS, Field, PageHeader, Panel, ProblemBanner, Row, Segmented, cx } from "../components/ui";
import { useRun } from "../hooks/useRun";
import { verifyFusion } from "../services/api";
import { useApp } from "../state";
import type { Classifier, VerifyResult } from "../types";

type Node = "face" | "voice" | "fusion" | "classifier" | "decision";

export default function Multimodal() {
  const { selectedId, refresh } = useApp();
  const [face, setFace] = useState<Blob | null>(null);
  const [voice, setVoice] = useState<Blob | null>(null);
  const [clf, setClf] = useState<Classifier>("svm");
  const [open, setOpen] = useState<Node>("fusion");
  const { busy, res, prob, run } = useRun<VerifyResult>();
  const s = res?.stages[0];
  const q = s?.quality as { face?: Record<string, unknown>; voice?: Record<string, unknown> } | null | undefined;

  const nodes: { id: Node; label: string; sub: string; icon: ReactNode; ready: boolean }[] = [
    { id: "face", label: "Face input", sub: face ? "Face ready" : "Waiting", icon: <ScanFace className="h-5 w-5" />, ready: !!face },
    { id: "voice", label: "Voice input", sub: voice ? "Voice ready" : "Waiting", icon: <Mic className="h-5 w-5" />, ready: !!voice },
    { id: "fusion", label: "Feature fusion", sub: "2,448 values joined", icon: <Merge className="h-5 w-5" />, ready: !!res },
    { id: "classifier", label: "Classifier", sub: clf === "svm" ? "SVM" : "Random Forest", icon: <Brain className="h-5 w-5" />, ready: !!res },
    { id: "decision", label: "Decision", sub: res ? res.verdict : "Pending", icon: <ShieldCheck className="h-5 w-5" />, ready: !!res },
  ];
  const detail: Record<Node, ReactNode> = {
    face: <p>The face is found with a Haar cascade, cropped to 128 × 128 pixels and equalised. HOG captures edge structure (1,764 values) and LBP captures skin texture (640 values).</p>,
    voice: <p>The recording is converted to 16 kHz mono and trimmed. MFCC means and deviations, plus zero-crossing rate and energy statistics, give 44 values.</p>,
    fusion: <p>Early fusion: each block is standardised using training data only, weighted so the face and the voice contribute equally, then joined into one 2,448-value vector <em>before</em> any classifier sees it. This is feature-level fusion, not an average of two scores.</p>,
    classifier: <p>One {clf === "svm" ? "support vector machine" : "random forest"} receives the fused vector of the probe and of each enrolled reference (differences, products, cosine and distance) and outputs the probability that both belong to the same person.</p>,
    decision: res ? <dl><Row k="Score">{s?.score?.toFixed(3) ?? "n/a"}</Row><Row k="Threshold">{s?.threshold?.toFixed(3) ?? "n/a"}</Row><Row k="Face quality">{q?.face ? (q.face as { ok?: boolean }).ok ? "Usable" : "Rejected" : "n/a"}</Row><Row k="Voice quality">{q?.voice ? (q.voice as { ok?: boolean }).ok ? "Usable" : "Rejected" : "n/a"}</Row></dl> : <p>The score is compared with a threshold chosen on validation sessions and frozen before testing.</p>,
  };

  return (
    <>
      <PageHeader title="Face and voice early fusion">Both inputs are merged into a single feature vector before classification, so the classifier can learn from the face and the voice together. Select a stage to inspect it.</PageHeader>
      <div className="mb-6 flex flex-wrap items-stretch gap-2" role="tablist" aria-label="Fusion pipeline">
        {nodes.map((n, i) => (
          <div key={n.id} className="flex items-center gap-2">
            <button role="tab" aria-selected={open === n.id} onClick={() => setOpen(n.id)}
              className={cx("flex min-w-[9.5rem] items-center gap-3 rounded-xl border px-4 py-3 text-left transition-colors", open === n.id ? "border-cyan bg-cyan/10" : "border-line bg-panel/50 hover:border-cyan/40")}>
              <span className={cx(n.ready ? "text-cyan" : "text-mute")}>{n.icon}</span>
              <span><span className="block text-sm font-semibold">{n.label}</span><span className="block text-xs text-mute">{n.sub}</span></span>
            </button>
            {i < nodes.length - 1 && <motion.span animate={busy ? { x: [0, 4, 0] } : {}} transition={{ repeat: Infinity, duration: 0.9, delay: i * 0.12 }}><ArrowRight className="h-4 w-4 text-mute" /></motion.span>}
          </div>))}
      </div>
      <div className="mb-6 rounded-xl border border-line bg-deep/60 p-4 text-sm leading-relaxed text-mute">{detail[open]}</div>
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-3">
          <Panel title="Face"><FaceCapture onChange={setFace} status={busy ? "scanning" : res ? (res.accepted ? "passed" : "failed") : "idle"} /></Panel>
          <Panel title="Voice"><VoiceCapture onChange={setVoice} prompt="My voice is my passport, verify me." /></Panel>
        </div>
        <div className="space-y-5 lg:col-span-2">
          <Panel title="Claim"><div className="space-y-4"><ParticipantPicker /><Field label="Classifier"><Segmented value={clf} onChange={setClf} options={CLASSIFIER_OPTIONS} /></Field>
            <Button busy={busy} disabled={!face || !voice || !selectedId} onClick={() => run(async () => { const r = await verifyFusion(selectedId, clf, face!, voice!); refresh(); setOpen("decision"); return r; })}>Verify with fusion</Button>
            {(!face || !voice) && <p className="text-xs text-mute">Both a face and a voice are required. A missing modality is never substituted.</p>}</div></Panel>
          <ProblemBanner problem={prob} />
          <VerdictPanel result={res} busy={busy} />
        </div>
      </div>
    </>
  );
}

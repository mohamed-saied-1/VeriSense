import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useState } from "react";
import { FingerprintCapture } from "../components/Capture";
import { ParticipantPicker } from "../components/ParticipantPicker";
import type { ScanStatus } from "../components/ScanFrame";
import { VerdictPanel } from "../components/Verdict";
import { Button, CLASSIFIER_OPTIONS, Field, PageHeader, Panel, Pill, ProblemBanner, Row, Segmented, cx } from "../components/ui";
import { useRun } from "../hooks/useRun";
import { analyzeFingerprint, verifySingle } from "../services/api";
import { useApp } from "../state";
import type { Classifier, FingerprintAnalysis, VerifyResult } from "../types";

const STAGES: { key: keyof FingerprintAnalysis["images"]; label: string; note: string }[] = [
  { key: "original", label: "Input", note: "Resized grayscale image." },
  { key: "enhanced", label: "Contrast", note: "CLAHE contrast enhancement." },
  { key: "gabor", label: "Ridge enhancement", note: "Oriented Gabor filters follow the local ridge direction." },
  { key: "binary", label: "Binarised", note: "Ridges separated from valleys inside the fingerprint area." },
  { key: "minutiae", label: "Minutiae", note: "Thinned ridges (cyan); ridge endings (red) and bifurcations (violet)." },
];

export default function FingerprintVerification() {
  const { selectedId, refresh } = useApp();
  const [blob, setBlob] = useState<Blob | null>(null);
  const [clf, setClf] = useState<Classifier>("svm");
  const [stage, setStage] = useState<keyof FingerprintAnalysis["images"]>("minutiae");
  const an = useRun<FingerprintAnalysis>();
  const ver = useRun<VerifyResult>();
  useEffect(() => { ver.reset(); if (blob) an.run(() => analyzeFingerprint(blob)); else an.reset(); /* eslint-disable-next-line */ }, [blob]);
  const status: ScanStatus = an.busy || ver.busy ? "scanning" : ver.res ? (ver.res.accepted ? "passed" : "failed") : "idle";
  const a = an.res;
  return (
    <>
      <PageHeader title="Fingerprint verification">Upload a scan from a compatible fingerprint reader. The image is enhanced with Gabor filters, thinned to ridge lines and reduced to minutiae, which are matched against the claimed person’s enrolled prints even when the finger is rotated or shifted.</PageHeader>
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-3">
          <Panel title="Scan"><FingerprintCapture onChange={setBlob} status={status} /></Panel>
          <Panel title="Processing stages" aside={a && <Pill tone={a.quality.ok ? "ok" : "bad"}>{a.quality.ok ? "Quality OK" : "Quality too low"}</Pill>}>
            {an.busy && <p className="text-sm text-mute">Analysing…</p>}
            <ProblemBanner problem={an.prob} />
            {!blob && <p className="text-sm text-mute">Upload an image to see each processing stage and the minutiae found.</p>}
            {a && (<>
              <div className="mb-3 flex flex-wrap gap-1.5">{STAGES.map((s) => <button key={s.key} onClick={() => setStage(s.key)} className={cx("rounded-full border px-3 py-1 text-sm", stage === s.key ? "border-cyan bg-cyan/10 text-cyan" : "border-line text-mute hover:text-text")}>{s.label}</button>)}</div>
              <AnimatePresence mode="wait"><motion.img key={stage} src={a.images[stage]} alt={STAGES.find((s) => s.key === stage)?.label} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="mx-auto aspect-square w-full max-w-sm rounded-xl bg-ink object-contain [image-rendering:pixelated]" /></AnimatePresence>
              <p className="mt-2 text-center text-sm text-mute">{STAGES.find((s) => s.key === stage)?.note}</p>
              <dl className="mt-3">
                <Row k="Minutiae found">{a.n_endings} endings, {a.n_bifurcations} bifurcations</Row>
                <Row k="Fingerprint area">{(a.quality.foreground_ratio * 100).toFixed(0)}% of image</Row>
                <Row k="Ridge clarity">{a.quality.mean_coherence.toFixed(2)}</Row>
                <Row k="Typical ridge spacing">{a.ridge_period_px} px</Row>
                {!a.quality.ok && <Row k="Problems">{a.quality.reasons.map((r) => r.replace(/_/g, " ")).join(", ")}</Row>}
              </dl></>)}
          </Panel>
        </div>
        <div className="space-y-5 lg:col-span-2">
          <Panel title="Claim"><div className="space-y-4"><ParticipantPicker /><Field label="Classifier"><Segmented value={clf} onChange={setClf} options={CLASSIFIER_OPTIONS} /></Field>
            <Button busy={ver.busy} disabled={!blob || !selectedId} onClick={() => ver.run(async () => { const r = await verifySingle("fingerprint", selectedId, clf, blob!); refresh(); return r; })}>Verify fingerprint</Button></div></Panel>
          <ProblemBanner problem={ver.prob} />
          <VerdictPanel result={ver.res} busy={ver.busy} />
        </div>
      </div>
    </>
  );
}

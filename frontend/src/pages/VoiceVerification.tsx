import { useEffect, useState } from "react";
import { VoiceCapture } from "../components/Capture";
import { ParticipantPicker } from "../components/ParticipantPicker";
import { VerdictPanel } from "../components/Verdict";
import { Button, CLASSIFIER_OPTIONS, Field, PageHeader, Panel, ProblemBanner, Row, Segmented } from "../components/ui";
import { useRun } from "../hooks/useRun";
import { analyzeVoice, verifySingle } from "../services/api";
import { useApp } from "../state";
import type { Classifier, VerifyResult } from "../types";

type Info = Awaited<ReturnType<typeof analyzeVoice>>;

export default function VoiceVerification() {
  const { selectedId, refresh } = useApp();
  const [blob, setBlob] = useState<Blob | null>(null);
  const [info, setInfo] = useState<Info | null>(null);
  const [clf, setClf] = useState<Classifier>("svm");
  const { busy, res, prob, run } = useRun<VerifyResult>();
  useEffect(() => { setInfo(null); if (blob) analyzeVoice(blob).then(setInfo).catch(() => setInfo(null)); }, [blob]);
  const q = info?.quality as { ok?: boolean; duration_s?: number; snr_db?: number; reasons?: string[] } | undefined;
  return (
    <>
      <PageHeader title="Voice verification">Speak the enrolment sentence. The system summarises your voice as MFCC, zero-crossing rate and energy statistics, then compares it with the claimed person’s enrolled recordings. A replayed recording is not detected.</PageHeader>
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-3">
          <Panel title="Recording"><VoiceCapture onChange={setBlob} prompt="My voice is my passport, verify me." /></Panel>
          <Panel title="What the system extracts">
            {!blob ? <p className="text-sm text-mute">Record or upload audio to see its quality checks and feature vector.</p>
              : !info ? <p className="text-sm text-mute">Analysing…</p>
              : (<dl>
                  <Row k="Duration">{q?.duration_s?.toFixed(2)} s</Row>
                  <Row k="Noise estimate (SNR proxy)">{q?.snr_db?.toFixed(1)} dB</Row>
                  <Row k="Quality">{q?.ok ? "Usable" : `Rejected: ${(q?.reasons ?? []).map((r) => r.replace(/_/g, " ")).join(", ")}`}</Row>
                  {info.features && (<>
                    <Row k="Feature vector">{info.features.dimension} values (20 MFCC means, 20 MFCC deviations, ZCR and RMS statistics)</Row>
                    <Row k="First MFCC means">{info.features.mfcc_mean.slice(0, 5).join(", ")}</Row>
                    <Row k="ZCR mean and deviation">{info.features.zcr_mean_std.join(", ")}</Row>
                    <Row k="RMS mean and deviation">{info.features.rms_mean_std.join(", ")}</Row></>)}
                </dl>)}
          </Panel>
        </div>
        <div className="space-y-5 lg:col-span-2">
          <Panel title="Claim">
            <div className="space-y-4">
              <ParticipantPicker />
              <Field label="Classifier"><Segmented value={clf} onChange={setClf} options={CLASSIFIER_OPTIONS} /></Field>
              <Button busy={busy} disabled={!blob || !selectedId} onClick={() => run(async () => { const r = await verifySingle("voice", selectedId, clf, blob!); refresh(); return r; })}>Verify voice</Button>
            </div>
          </Panel>
          <ProblemBanner problem={prob} />
          <VerdictPanel result={res} busy={busy} />
        </div>
      </div>
    </>
  );
}

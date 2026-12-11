import { useState } from "react";
import { FaceCapture } from "../components/Capture";
import { ParticipantPicker } from "../components/ParticipantPicker";
import type { ScanStatus } from "../components/ScanFrame";
import { VerdictPanel } from "../components/Verdict";
import { Button, CLASSIFIER_OPTIONS, Field, PageHeader, Panel, ProblemBanner, Segmented } from "../components/ui";
import { useRun } from "../hooks/useRun";
import { verifySingle } from "../services/api";
import { useApp } from "../state";
import type { Classifier, VerifyResult } from "../types";

export default function FaceVerification() {
  const { selectedId, refresh } = useApp();
  const [blob, setBlob] = useState<Blob | null>(null);
  const [clf, setClf] = useState<Classifier>("svm");
  const { busy, res, prob, run } = useRun<VerifyResult>();
  const status: ScanStatus = busy ? "scanning" : res ? (res.accepted ? "passed" : "failed") : "idle";
  return (
    <>
      <PageHeader title="Face verification">Claim an identity, present a face, and the system compares it with that person’s enrolled samples using Haar detection, HOG and LBP features and your chosen classifier. This is a prototype: a printed photo can fool it.</PageHeader>
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-3">
          <FaceCapture onChange={setBlob} status={status} />
        </div>
        <div className="space-y-5 lg:col-span-2">
          <Panel title="Claim">
            <div className="space-y-4">
              <ParticipantPicker />
              <Field label="Classifier"><Segmented value={clf} onChange={setClf} options={CLASSIFIER_OPTIONS} /></Field>
              <Button busy={busy} disabled={!blob || !selectedId} onClick={() => run(async () => { const r = await verifySingle("face", selectedId, clf, blob!); refresh(); return r; })}>Verify face</Button>
            </div>
          </Panel>
          <ProblemBanner problem={prob} />
          <VerdictPanel result={res} busy={busy} />
        </div>
      </div>
    </>
  );
}

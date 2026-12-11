import { motion } from "framer-motion";
import { ShieldCheck, ShieldX } from "lucide-react";
import type { VerifyResult } from "../types";
import { Panel, Pill, Ring, Row, Skeleton, num } from "./ui";

/** Single-decision result: verdict, score against its threshold, and the stated reason. Nothing here is computed in the browser. */
export function VerdictPanel({ result, busy }: { result: VerifyResult | null; busy: boolean }) {
  if (busy) return <Panel title="Result"><Skeleton className="mb-3 h-28" /><Skeleton className="h-16" /></Panel>;
  if (!result) return <Panel title="Result"><p className="text-sm text-mute">Run a verification to see the score, threshold and decision here.</p></Panel>;
  const tone = result.accepted ? "ok" : "bad";
  return (
    <Panel title="Result" aside={<Pill tone={tone}>{result.verdict}</Pill>}>
      <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
        <div className="flex items-center gap-5">
          {result.score !== null ? <Ring value={result.score} threshold={result.threshold} tone={tone} sub="score" />
            : <div className="grid h-[132px] w-[132px] place-items-center rounded-full border border-line text-center text-xs text-mute">No score<br />(input rejected)</div>}
          <div className="min-w-0">
            <div className="flex items-center gap-2 font-display text-xl font-semibold">
              {result.accepted ? <ShieldCheck className="h-6 w-6 text-ok" /> : <ShieldX className="h-6 w-6 text-bad" />}
              {result.accepted ? "Identity verified" : "Identity not verified"}
            </div>
            <p className="mt-1 text-sm leading-relaxed text-mute">{result.explanation}</p>
          </div>
        </div>
        <dl>
          <Row k="Model">{result.model_used ?? "n/a"}</Row>
          <Row k="Score">{num(result.score)}</Row>
          <Row k="Decision threshold">{num(result.threshold)}</Row>
          <Row k="Processing time">{result.processing_ms.toFixed(0)} ms</Row>
        </dl>
        {result.stages[0]?.reasons.length > 0 && <p className="text-sm text-warn">Quality issues: {result.stages[0].reasons.map((r) => r.replace(/_/g, " ")).join(", ")}.</p>}
      </motion.div>
    </Panel>
  );
}

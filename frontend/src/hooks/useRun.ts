import { useCallback, useState } from "react";
import { problem } from "../services/api";
import type { Problem } from "../types";

/** Wraps one async request: busy flag, result, and a displayable problem. Keeps pages free of try/catch boilerplate. */
export function useRun<T>() {
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<T | null>(null);
  const [prob, setProb] = useState<Problem | null>(null);
  const run = useCallback(async (fn: () => Promise<T>) => {
    setBusy(true); setProb(null); setRes(null);
    try { const r = await fn(); setRes(r); return r; } catch (e) { setProb(problem(e)); return null; } finally { setBusy(false); }
  }, []);
  const reset = useCallback(() => { setRes(null); setProb(null); }, []);
  return { busy, res, prob, run, reset };
}

import { AnimatePresence, motion } from "framer-motion";
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, listParticipants } from "./services/api";
import type { Participant } from "./types";

export interface Grant { token: string; expiresAt: string; participantId: string; method: string }
interface Ctx {
  participants: Participant[]; loading: boolean; refresh: () => Promise<void>; selectedId: string; setSelectedId: (id: string) => void;
  grant: Grant | null; setGrant: (g: Grant | null) => void; toast: (msg: string, kind?: "ok" | "bad" | "info") => void; backendUp: boolean | null;
}
const AppCtx = createContext<Ctx | null>(null);
export const useApp = () => { const c = useContext(AppCtx); if (!c) throw new Error("useApp outside provider"); return c; };

export function AppProvider({ children }: { children: ReactNode }) {
  const [participants, setParticipants] = useState<Participant[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedId, setSelectedId] = useState(() => sessionStorage.getItem("vs_selected") ?? "");
  const [grant, setGrant] = useState<Grant | null>(null);
  const [backendUp, setBackendUp] = useState<boolean | null>(null);
  const [toasts, setToasts] = useState<{ id: number; msg: string; kind: string }[]>([]);

  const refresh = useCallback(async () => {
    try { setParticipants(await listParticipants()); setBackendUp(true); } catch { setBackendUp(false); } finally { setLoading(false); }
  }, []);
  useEffect(() => { refresh(); const t = window.setInterval(() => api.get("/api/health").then(() => setBackendUp(true)).catch(() => setBackendUp(false)), 15000); return () => clearInterval(t); }, [refresh]);
  useEffect(() => { sessionStorage.setItem("vs_selected", selectedId); }, [selectedId]);

  const toast = useCallback((msg: string, kind: "ok" | "bad" | "info" = "info") => {
    const id = Date.now() + Math.random();
    setToasts((t) => [...t, { id, msg, kind }]);
    window.setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 4200);
  }, []);

  const value = useMemo(() => ({ participants, loading, refresh, selectedId, setSelectedId, grant, setGrant, toast, backendUp }), [participants, loading, refresh, selectedId, grant, toast, backendUp]);
  return (
    <AppCtx.Provider value={value}>
      {children}
      <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2" aria-live="polite">
        <AnimatePresence>
          {toasts.map((t) => (
            <motion.div key={t.id} initial={{ opacity: 0, x: 24 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: 24 }}
              className={`pointer-events-auto rounded-xl border px-4 py-3 text-sm shadow-lg backdrop-blur ${t.kind === "ok" ? "border-ok/40 bg-ok/10" : t.kind === "bad" ? "border-bad/40 bg-bad/10" : "border-line bg-panel/90"}`}>
              {t.msg}
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
    </AppCtx.Provider>
  );
}

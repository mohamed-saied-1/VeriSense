import { AnimatePresence, motion } from "framer-motion";
import { AudioLines, BarChart3, Database, FlaskConical, Fingerprint, GitBranch, Layers, LayoutDashboard, Menu, Mic, ScanFace, Settings as Cog, UserPlus, X } from "lucide-react";
import { useState } from "react";
import { NavLink, useLocation, useOutlet } from "react-router-dom";
import { cx } from "../components/ui";
import { useApp } from "../state";

const NAV: { heading: string; items: { to: string; label: string; icon: typeof Mic }[] }[] = [
  { heading: "Overview", items: [{ to: "/", label: "Dashboard", icon: LayoutDashboard }] },
  { heading: "Collect data", items: [{ to: "/enroll", label: "Enrollment", icon: UserPlus }, { to: "/dataset", label: "Dataset manager", icon: Database }] },
  { heading: "Verify identity", items: [
    { to: "/face", label: "Face", icon: ScanFace }, { to: "/voice", label: "Voice", icon: Mic }, { to: "/fingerprint", label: "Fingerprint", icon: Fingerprint },
    { to: "/multimodal", label: "Face + voice fusion", icon: Layers }, { to: "/hierarchical", label: "Hierarchical", icon: GitBranch }, { to: "/commands", label: "Voice commands", icon: AudioLines }] },
  { heading: "Evaluate", items: [{ to: "/lab", label: "Model laboratory", icon: FlaskConical }, { to: "/experiments", label: "Experiments", icon: BarChart3 }] },
  { heading: "System", items: [{ to: "/settings", label: "Settings and privacy", icon: Cog }] },
];

function Nav({ onNavigate }: { onNavigate?: () => void }) {
  const { backendUp } = useApp();
  return (
    <nav className="flex h-full flex-col gap-5 overflow-y-auto p-4 scrollbar-thin" aria-label="Main">
      <div className="flex items-center gap-2.5 px-2 pt-1">
        <svg viewBox="0 0 32 32" className="h-7 w-7" aria-hidden><circle cx="16" cy="16" r="13" fill="none" stroke="#00D4FF" strokeWidth="2.5" strokeDasharray="60 22" /><circle cx="16" cy="16" r="5" fill="#8B5CF6" /></svg>
        <span className="font-display text-lg font-semibold tracking-tight">VeriSense</span>
      </div>
      {NAV.map((g) => (
        <div key={g.heading}>
          <p className="mb-1.5 px-2 text-xs font-semibold text-mute">{g.heading}</p>
          {g.items.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.to === "/"} onClick={onNavigate}
              className={({ isActive }) => cx("relative flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors", isActive ? "bg-cyan/10 text-cyan" : "text-mute hover:bg-deep hover:text-text")}>
              {({ isActive }) => (<>{isActive && <motion.span layoutId="nav-active" className="absolute left-0 top-1.5 h-6 w-0.5 rounded bg-cyan" />}<n.icon className="h-[18px] w-[18px]" />{n.label}</>)}
            </NavLink>
          ))}
        </div>
      ))}
      <div className="mt-auto rounded-lg border border-line px-3 py-2.5 text-xs text-mute">
        <span className={cx("mr-2 inline-block h-2 w-2 rounded-full", backendUp === null ? "bg-mute" : backendUp ? "bg-ok" : "bg-bad")} />
        {backendUp === null ? "Checking backend" : backendUp ? "Backend connected, processing locally" : "Backend offline"}
      </div>
    </nav>
  );
}

export function Shell() {
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  const outlet = useOutlet();   // not <Outlet/>: an exiting page must keep ITS element, or every page mounts twice mid-transition
  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[17rem_1fr]">
      <aside className="sticky top-0 hidden h-screen border-r border-line bg-deep/70 backdrop-blur lg:block"><Nav /></aside>
      <div className="flex items-center justify-between border-b border-line bg-deep/80 px-4 py-3 lg:hidden">
        <span className="font-display text-lg font-semibold">VeriSense</span>
        <button aria-label="Open menu" onClick={() => setOpen(true)} className="rounded-lg p-2 hover:bg-panel"><Menu className="h-5 w-5" /></button>
      </div>
      <AnimatePresence>
        {open && (
          <motion.div className="fixed inset-0 z-40 lg:hidden" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div className="absolute inset-0 bg-black/60" onClick={() => setOpen(false)} />
            <motion.div className="absolute inset-y-0 left-0 w-72 bg-deep" initial={{ x: -288 }} animate={{ x: 0 }} exit={{ x: -288 }} transition={{ type: "tween", duration: 0.2 }}>
              <button aria-label="Close menu" onClick={() => setOpen(false)} className="absolute right-3 top-3 rounded-lg p-2 hover:bg-panel"><X className="h-5 w-5" /></button>
              <Nav onNavigate={() => setOpen(false)} />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
      <AnimatePresence mode="wait">
        <motion.main key={loc.pathname} className="mx-auto w-full max-w-6xl px-5 py-8 lg:px-10 lg:py-10" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.18 }}>
          {outlet}
        </motion.main>
      </AnimatePresence>
    </div>
  );
}

import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, CircleDashed, Loader2, MinusCircle, XCircle } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import type { Classifier, Problem, StageStatus } from "../types";

export const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "n/a" : `${(v * 100).toFixed(d)}%`);
export const num = (v: number | null | undefined, d = 3) => (v === null || v === undefined ? "n/a" : v.toFixed(d));
export const cx = (...c: (string | false | null | undefined)[]) => c.filter(Boolean).join(" ");

export function PageHeader({ title, children, actions }: { title: string; children?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-8 flex flex-wrap items-end justify-between gap-4">
      <div className="max-w-2xl">
        <h1 className="font-display text-[1.7rem] font-semibold leading-tight tracking-tight">{title}</h1>
        {children && <p className="mt-2 text-[0.95rem] leading-relaxed text-mute">{children}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  );
}

export function Panel({ title, aside, children, className }: { title?: string; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cx("rounded-2xl border border-line bg-panel/60 p-5 backdrop-blur-sm", className)}>
      {(title || aside) && (
        <div className="mb-4 flex items-center justify-between gap-3">
          {title && <h2 className="font-display text-base font-semibold">{title}</h2>}
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

type BtnProps = React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "ghost" | "danger"; busy?: boolean; icon?: ReactNode };
export function Button({ variant = "primary", busy, icon, children, className, disabled, ...rest }: BtnProps) {
  const base = "inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-45";
  const v = {
    primary: "bg-cyan text-ink hover:bg-[#33DDFF]",
    ghost: "border border-line bg-deep/60 text-text hover:border-cyan/50 hover:bg-deep",
    danger: "border border-bad/40 bg-bad/10 text-bad hover:bg-bad/20",
  }[variant];
  return (
    <button className={cx(base, v, className)} disabled={disabled || busy} {...rest}>
      {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : icon}
      {children}
    </button>
  );
}

export function Pill({ tone = "mute", children }: { tone?: "ok" | "bad" | "warn" | "cyan" | "violet" | "mute"; children: ReactNode }) {
  const t = { ok: "bg-ok/12 text-ok", bad: "bg-bad/12 text-bad", warn: "bg-warn/12 text-warn", cyan: "bg-cyan/12 text-cyan", violet: "bg-violet/15 text-violet", mute: "bg-line/60 text-mute" }[tone];
  return <span className={cx("inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold", t)}>{children}</span>;
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx("animate-shimmer rounded-lg bg-gradient-to-r from-line/40 via-line to-line/40 bg-[length:200%_100%]", className)} />;
}

export function EmptyState({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="rounded-xl border border-dashed border-line px-6 py-10 text-center">
      <p className="font-display text-base font-semibold">{title}</p>
      {children && <p className="mx-auto mt-1.5 max-w-md text-sm text-mute">{children}</p>}
      {action && <div className="mt-4 flex justify-center">{action}</div>}
    </div>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-sm font-medium text-text/90">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-mute">{hint}</span>}
    </label>
  );
}

export const inputCls = "w-full rounded-lg border border-line bg-deep px-3 py-2 text-sm text-text placeholder:text-mute/70 focus:border-cyan/60";

export function Segmented<T extends string>({ value, onChange, options }: { value: T; onChange: (v: T) => void; options: { value: T; label: string }[] }) {
  return (
    <div className="inline-flex rounded-lg border border-line bg-deep p-0.5" role="radiogroup">
      {options.map((o) => (
        <button key={o.value} role="radio" aria-checked={value === o.value} onClick={() => onChange(o.value)}
          className={cx("rounded-md px-3 py-1.5 text-sm font-medium transition-colors", value === o.value ? "bg-cyan/15 text-cyan" : "text-mute hover:text-text")}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export const CLASSIFIER_OPTIONS: { value: Classifier; label: string }[] = [{ value: "svm", label: "SVM" }, { value: "rf", label: "Random Forest" }];

export function StatusIcon({ status, className = "h-5 w-5" }: { status: StageStatus; className?: string }) {
  if (status === "passed") return <CheckCircle2 className={cx(className, "text-ok")} />;
  if (status === "failed") return <XCircle className={cx(className, "text-bad")} />;
  if (status === "processing") return <Loader2 className={cx(className, "animate-spin text-cyan")} />;
  if (status === "skipped") return <MinusCircle className={cx(className, "text-mute")} />;
  return <CircleDashed className={cx(className, "text-mute")} />;
}

/** Circular score gauge. `threshold` draws the decision tick so the score is read against it. */
export function Ring({ value, threshold, tone, size = 132, label, sub }: { value: number; threshold?: number | null; tone: "ok" | "bad" | "cyan"; size?: number; label?: string; sub?: string }) {
  const r = 52, c = 2 * Math.PI * r, color = { ok: "#22C55E", bad: "#EF4444", cyan: "#00D4FF" }[tone];
  const clamped = Math.max(0, Math.min(1, value));
  const tickAngle = threshold !== null && threshold !== undefined ? threshold * 360 - 90 : null;
  return (
    <div className="relative" style={{ width: size, height: size }}>
      <svg viewBox="0 0 132 132" width={size} height={size} role="img" aria-label={label ?? "score"}>
        <circle cx="66" cy="66" r={r} fill="none" stroke="#1E2D47" strokeWidth="9" />
        <motion.circle cx="66" cy="66" r={r} fill="none" stroke={color} strokeWidth="9" strokeLinecap="round" strokeDasharray={c}
          initial={{ strokeDashoffset: c }} animate={{ strokeDashoffset: c * (1 - clamped) }} transition={{ duration: 0.9, ease: "easeOut" }} transform="rotate(-90 66 66)" />
        {tickAngle !== null && (
          <g transform={`rotate(${tickAngle} 66 66)`}><line x1={66 + r - 8} y1="66" x2={66 + r + 8} y2="66" stroke="#F1F5F9" strokeWidth="2.5" /></g>
        )}
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="tabular font-display text-2xl font-semibold">{label ?? clamped.toFixed(2)}</span>
        {sub && <span className="text-xs text-mute">{sub}</span>}
      </div>
    </div>
  );
}

export function Meter({ value, threshold, tone = "cyan" }: { value: number; threshold?: number | null; tone?: "ok" | "bad" | "cyan" }) {
  const color = { ok: "bg-ok", bad: "bg-bad", cyan: "bg-cyan" }[tone];
  return (
    <div className="relative h-2 rounded-full bg-line">
      <motion.div className={cx("h-2 rounded-full", color)} initial={{ width: 0 }} animate={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} transition={{ duration: 0.7, ease: "easeOut" }} />
      {threshold !== null && threshold !== undefined && <div className="absolute -top-1 h-4 w-0.5 rounded bg-text" style={{ left: `${Math.min(1, threshold) * 100}%` }} title={`threshold ${threshold.toFixed(3)}`} />}
    </div>
  );
}

/** Backend problems come with codes; give each a next step instead of a bare error. */
export function ProblemBanner({ problem }: { problem: Problem | null }) {
  return (
    <AnimatePresence>
      {problem && (
        <motion.div initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} role="alert"
          className="flex gap-3 rounded-xl border border-warn/35 bg-warn/8 p-4 text-sm">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-warn" />
          <div>
            <p className="font-medium text-text">{problem.message}</p>
            {problem.reasons.length > 0 && <p className="mt-1 text-mute">Details: {problem.reasons.map((r) => r.replace(/_/g, " ")).join(", ")}.</p>}
            {problem.code === "model_not_trained" && <p className="mt-1 text-mute">Open the <Link className="text-cyan underline" to="/lab">Model Laboratory</Link> and run training once enough samples are enrolled.</p>}
            {problem.code === "not_enrolled" && <p className="mt-1 text-mute">Add samples for this person in <Link className="text-cyan underline" to="/enroll">Enrollment</Link>.</p>}
            {problem.code === "forbidden" && <p className="mt-1 text-mute">Enter the administrator token in <Link className="text-cyan underline" to="/settings">Settings</Link>.</p>}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function Row({ k, children }: { k: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 border-b border-line/60 py-2 text-sm last:border-0">
      <dt className="text-mute">{k}</dt><dd className="tabular text-right font-medium">{children}</dd>
    </div>
  );
}

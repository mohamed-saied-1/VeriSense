import { AnimatePresence, motion } from "framer-motion";
import type { ReactNode } from "react";

export type ScanStatus = "idle" | "scanning" | "passed" | "failed";
const TONE: Record<ScanStatus, string> = { idle: "#00D4FF", scanning: "#00D4FF", passed: "#22C55E", failed: "#EF4444" };

/** The signature element: a viewport held by four corner brackets. A sweep line runs only while a scan is in progress,
 *  and the frame takes the verdict colour afterwards. `box` (image px) draws an animated detection rectangle. */
export function ScanFrame({ children, status = "idle", box, imageSize, aspect = "4 / 3", className = "" }: {
  children?: ReactNode; status?: ScanStatus; box?: number[] | null; imageSize?: number[] | null; aspect?: string; className?: string;
}) {
  const c = TONE[status];
  const corner = (pos: string) => <span aria-hidden className={`absolute h-7 w-7 transition-colors duration-300 ${pos}`} style={{ borderColor: c }} />;
  return (
    <div className={`relative overflow-hidden rounded-2xl bg-ink ${className}`} style={{ aspectRatio: aspect }}>
      <div className="absolute inset-0">{children}</div>
      <div className="pointer-events-none absolute inset-2">
        {corner("left-0 top-0 rounded-tl-lg border-l-2 border-t-2")}{corner("right-0 top-0 rounded-tr-lg border-r-2 border-t-2")}
        {corner("bottom-0 left-0 rounded-bl-lg border-b-2 border-l-2")}{corner("bottom-0 right-0 rounded-br-lg border-b-2 border-r-2")}
      </div>
      <AnimatePresence>
        {status === "scanning" && (
          <motion.div key="sweep" className="pointer-events-none absolute inset-x-3 h-0.5 rounded"
            style={{ background: `linear-gradient(90deg, transparent, ${c}, transparent)`, boxShadow: `0 0 14px ${c}` }}
            initial={{ top: "6%", opacity: 0 }} animate={{ top: ["6%", "94%"], opacity: 1 }} exit={{ opacity: 0 }}
            transition={{ top: { duration: 1.6, repeat: Infinity, repeatType: "reverse", ease: "easeInOut" }, opacity: { duration: 0.2 } }} />
        )}
      </AnimatePresence>
      <AnimatePresence>
        {box && imageSize && (
          <motion.div key={box.join("-")} className="pointer-events-none absolute rounded-md border-2"
            style={{ borderColor: c, left: `${(box[0] / imageSize[0]) * 100}%`, top: `${(box[1] / imageSize[1]) * 100}%`, width: `${(box[2] / imageSize[0]) * 100}%`, height: `${(box[3] / imageSize[1]) * 100}%` }}
            initial={{ opacity: 0, scale: 1.12 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }} />
        )}
      </AnimatePresence>
    </div>
  );
}

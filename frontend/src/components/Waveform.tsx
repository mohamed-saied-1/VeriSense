import { useEffect, useRef } from "react";

/** Live oscilloscope when an AnalyserNode is supplied, otherwise a static envelope from `peaks`. */
export function Waveform({ analyser, peaks, active = false, height = 88 }: { analyser?: AnalyserNode | null; peaks?: Float32Array | null; active?: boolean; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current; if (!cv) return;
    const g = cv.getContext("2d")!; let raf = 0;
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = height; cv.width = w * dpr; cv.height = h * dpr; g.scale(dpr, dpr);
    const line = (pts: number[], color: string, width: number) => {
      g.beginPath(); g.lineWidth = width; g.strokeStyle = color; g.lineJoin = "round";
      pts.forEach((y, i) => { const x = (i / (pts.length - 1)) * w; i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke();
    };
    const draw = () => {
      g.clearRect(0, 0, w, h);
      g.strokeStyle = "#1E2D47"; g.lineWidth = 1; g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
      if (analyser) {
        const d = new Uint8Array(analyser.fftSize); analyser.getByteTimeDomainData(d);
        const pts = Array.from(d, (v) => h / 2 + ((v - 128) / 128) * (h / 2 - 6));
        line(pts.map((y) => h - y), "rgba(139,92,246,0.55)", 2); line(pts, "#00D4FF", 2);
        raf = requestAnimationFrame(draw);
      } else if (peaks && peaks.length) {
        const bw = w / peaks.length;
        peaks.forEach((p, i) => { const bh = Math.max(2, p * (h - 8)); g.fillStyle = "#00D4FF"; g.fillRect(i * bw + 1, (h - bh) / 2, Math.max(1, bw - 2), bh); });
      }
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [analyser, peaks, active, height]);
  return <canvas ref={ref} className="w-full rounded-lg bg-deep" style={{ height }} aria-label="Audio waveform" />;
}

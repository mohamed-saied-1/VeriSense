import { useCallback, useEffect, useRef, useState } from "react";
import { toWav16k } from "../services/wav";
import type { DeviceState } from "./useCamera";

export interface Recording { wav: Blob; url: string; seconds: number }

export function useRecorder() {
  const [state, setState] = useState<DeviceState>("idle");
  const [error, setError] = useState<string | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
  const rec = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const ctx = useRef<AudioContext | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const timer = useRef<number>();
  const started = useRef(0);

  const cleanup = useCallback(() => {
    window.clearInterval(timer.current);
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    ctx.current?.close().catch(() => undefined);
    ctx.current = null;
    setAnalyser(null);
  }, []);

  const start = useCallback(async () => {
    setError(null); setSeconds(0);
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("unsupported");
      const s = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, channelCount: 1 } });
      stream.current = s;
      const ac = new AudioContext();
      ctx.current = ac;
      const an = ac.createAnalyser(); an.fftSize = 1024;
      ac.createMediaStreamSource(s).connect(an);
      setAnalyser(an);
      chunks.current = [];
      const mr = new MediaRecorder(s);
      mr.ondataavailable = (e) => { if (e.data.size) chunks.current.push(e.data); };
      mr.start();
      rec.current = mr;
      started.current = Date.now();
      timer.current = window.setInterval(() => setSeconds((Date.now() - started.current) / 1000), 100);
      setState("live");
    } catch (e) {
      cleanup();
      const name = e instanceof DOMException ? e.name : "";
      setError(name === "NotAllowedError" ? "Microphone permission was blocked. Allow it in the address bar, or upload a WAV file instead."
        : name === "NotFoundError" ? "No microphone was found on this device. Upload a WAV file instead."
        : "The microphone could not be started. Use localhost or HTTPS, or upload a WAV file instead.");
      setState("error");
    }
  }, [cleanup]);

  const stop = useCallback((): Promise<Recording> => new Promise((resolve, reject) => {
    const mr = rec.current;
    if (!mr || mr.state === "inactive") return reject(new Error("Not recording."));
    mr.onstop = async () => {
      const secs = (Date.now() - started.current) / 1000;
      cleanup();
      try {
        const wav = await toWav16k(new Blob(chunks.current, { type: mr.mimeType }));
        setState("idle");
        resolve({ wav, url: URL.createObjectURL(wav), seconds: secs });
      } catch { setState("error"); setError("The recording could not be converted to WAV. Try again or upload a WAV file."); reject(new Error("decode")); }
    };
    mr.stop();
  }), [cleanup]);

  useEffect(() => cleanup, [cleanup]);
  return { state, error, seconds, analyser, start, stop };
}

import { useCallback, useEffect, useRef, useState } from "react";

export type DeviceState = "idle" | "starting" | "live" | "error";

function deviceMessage(e: unknown, what: string): string {
  const name = e instanceof DOMException ? e.name : "";
  if (!navigator.mediaDevices?.getUserMedia) return `This browser cannot access the ${what}. Use localhost or HTTPS, or upload a file instead.`;
  if (name === "NotAllowedError") return `${what[0].toUpperCase() + what.slice(1)} permission was blocked. Allow it in the address bar, or upload a file instead.`;
  if (name === "NotFoundError") return `No ${what} was found on this device. Connect one, or upload a file instead.`;
  if (name === "NotReadableError") return `The ${what} is in use by another application.`;
  return `The ${what} could not be started.`;
}

export function useCamera() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [state, setState] = useState<DeviceState>("idle");
  const [error, setError] = useState<string | null>(null);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setState("idle");
  }, []);

  const start = useCallback(async () => {
    setState("starting"); setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: "user" } });
      streamRef.current = stream;
      if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play(); }
      setState("live");
    } catch (e) { setError(deviceMessage(e, "camera")); setState("error"); }
  }, []);

  /** Grab the current frame as PNG, with its size (to map detection boxes onto the preview). */
  const capture = useCallback((): Promise<{ blob: Blob; width: number; height: number }> => new Promise((resolve, reject) => {
    const v = videoRef.current;
    if (!v || !v.videoWidth) return reject(new Error("Camera is not ready."));
    const c = document.createElement("canvas");
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext("2d")!.drawImage(v, 0, 0);
    c.toBlob((b) => (b ? resolve({ blob: b, width: c.width, height: c.height }) : reject(new Error("Capture failed."))), "image/png");
  }), []);

  useEffect(() => stop, [stop]);
  return { videoRef, state, error, start, stop, capture };
}

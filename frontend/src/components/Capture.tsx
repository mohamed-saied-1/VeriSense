import { Camera, Fingerprint, ImageUp, Mic, RotateCcw, Square, Upload, VideoOff } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useCamera } from "../hooks/useCamera";
import { useRecorder } from "../hooks/useRecorder";
import { analyzeFace } from "../services/api";
import { toWav16k, waveformPeaks } from "../services/wav";
import { ScanFrame, type ScanStatus } from "./ScanFrame";
import { Waveform } from "./Waveform";
import { Button, Pill } from "./ui";

const hiddenInput = (ref: React.RefObject<HTMLInputElement>, accept: string, onFile: (f: File) => void) => (
  <input ref={ref} type="file" accept={accept} className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ""; }} />
);

/** Camera or image upload -> face check -> a blob the parent can send. The parent only receives a blob when a usable face was found. */
export function FaceCapture({ onChange, status = "idle", label = "Face" }: { onChange: (blob: Blob | null) => void; status?: ScanStatus; label?: string }) {
  const cam = useCamera();
  const file = useRef<HTMLInputElement>(null);
  const [still, setStill] = useState<{ url: string; box: number[] | null; size: number[] } | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [liveBox, setLiveBox] = useState<{ box: number[]; size: number[] } | null>(null);
  const [liveDetect, setLiveDetect] = useState(false);
  const [busy, setBusy] = useState(false);

  // Live detection is opt-in and throttled (one request every 1.5 s) so the backend is not hit continuously.
  useEffect(() => {
    if (!liveDetect || cam.state !== "live") { setLiveBox(null); return; }
    let stopped = false;
    const t = window.setInterval(async () => {
      try { const { blob } = await cam.capture(); const a = await analyzeFace(blob); if (!stopped) setLiveBox(a.face_box ? { box: a.face_box, size: a.image_size } : null); } catch { /* ignore transient */ }
    }, 1500);
    return () => { stopped = true; clearInterval(t); };
  }, [liveDetect, cam.state, cam]);

  const accept = async (blob: Blob) => {
    setBusy(true); setNote(null);
    try {
      const a = await analyzeFace(blob);
      setStill({ url: URL.createObjectURL(blob), box: a.face_box, size: a.image_size });
      const q = a.quality as { ok?: boolean; reasons?: string[] };
      if (!a.face_found) { setNote("No face detected. Face the camera in even light and try again."); onChange(null); }
      else if (!q.ok) { setNote(`Face found, but the image is not usable: ${(q.reasons ?? []).map((r) => r.replace(/_/g, " ")).join(", ")}.`); onChange(null); }
      else onChange(blob);
    } catch { setNote("The image could not be analysed. Check that the backend is running."); onChange(null); }
    finally { setBusy(false); }
  };
  const snap = async () => { try { const { blob } = await cam.capture(); cam.stop(); await accept(blob); } catch { setNote("Camera is not ready yet."); } };
  const retake = () => { setStill(null); setNote(null); onChange(null); };

  return (
    <div className="space-y-3">
      <ScanFrame status={busy ? "scanning" : status} box={still ? still.box : liveBox?.box} imageSize={still ? still.size : liveBox?.size}>
        {still ? <img src={still.url} alt={`${label} sample`} className="h-full w-full object-cover" />
          : <video ref={cam.videoRef} muted playsInline className={`h-full w-full object-cover ${cam.state === "live" ? "" : "hidden"}`} />}
        {!still && cam.state !== "live" && (
          <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center text-sm text-mute">
            {cam.state === "error" ? <VideoOff className="h-8 w-8 text-warn" /> : <Camera className="h-8 w-8" />}
            <p>{cam.error ?? "Start the camera or upload a photo."}</p>
          </div>
        )}
      </ScanFrame>
      {note && <p role="alert" className="text-sm text-warn">{note}</p>}
      <div className="flex flex-wrap items-center gap-2">
        {still ? <Button variant="ghost" icon={<RotateCcw className="h-4 w-4" />} onClick={retake}>Retake</Button>
          : cam.state === "live" ? (<><Button icon={<Camera className="h-4 w-4" />} onClick={snap} busy={busy}>Capture and scan</Button><Button variant="ghost" onClick={cam.stop}>Stop camera</Button>
            <label className="flex cursor-pointer items-center gap-2 text-sm text-mute"><input type="checkbox" checked={liveDetect} onChange={(e) => setLiveDetect(e.target.checked)} /> Show live face box</label></>)
          : <Button variant="ghost" icon={<Camera className="h-4 w-4" />} onClick={cam.start} busy={cam.state === "starting"}>Start camera</Button>}
        {!still && <Button variant="ghost" icon={<ImageUp className="h-4 w-4" />} onClick={() => file.current?.click()}>Upload photo</Button>}
        {hiddenInput(file, "image/*", accept)}
      </div>
    </div>
  );
}

/** Microphone or audio upload -> 16 kHz mono WAV blob with live waveform, timer and playback. */
export function VoiceCapture({ onChange, prompt, maxSeconds = 8 }: { onChange: (blob: Blob | null) => void; prompt?: string; maxSeconds?: number }) {
  const rec = useRecorder();
  const file = useRef<HTMLInputElement>(null);
  const [clip, setClip] = useState<{ url: string; peaks: Float32Array; seconds: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const finish = async () => {
    try { const r = await rec.stop(); setClip({ url: r.url, peaks: await waveformPeaks(r.wav), seconds: r.seconds }); onChange(r.wav); } catch { onChange(null); }
  };
  useEffect(() => { if (rec.state === "live" && rec.seconds >= maxSeconds) void finish(); /* eslint-disable-next-line */ }, [rec.seconds, rec.state]);
  const upload = async (f: File) => {
    setErr(null);
    try { const wav = await toWav16k(f); setClip({ url: URL.createObjectURL(wav), peaks: await waveformPeaks(wav), seconds: wav.size / 32000 }); onChange(wav); }
    catch { setErr("That file could not be read as audio. Use a WAV, MP3 or OGG file."); onChange(null); }
  };
  const reset = () => { setClip(null); onChange(null); setErr(null); };

  return (
    <div className="space-y-3">
      {prompt && <p className="rounded-lg border border-line bg-deep px-4 py-3 text-sm">Say: <span className="font-semibold text-cyan">“{prompt}”</span></p>}
      <Waveform analyser={rec.analyser} peaks={clip?.peaks} active={rec.state === "live"} />
      <div className="flex flex-wrap items-center gap-2">
        {rec.state === "live" ? (<><Button variant="danger" icon={<Square className="h-4 w-4" />} onClick={finish}>Stop</Button><Pill tone="bad">Recording {rec.seconds.toFixed(1)} s</Pill></>)
          : clip ? <Button variant="ghost" icon={<RotateCcw className="h-4 w-4" />} onClick={reset}>Record again</Button>
          : <Button icon={<Mic className="h-4 w-4" />} onClick={rec.start}>Start recording</Button>}
        {!clip && rec.state !== "live" && <Button variant="ghost" icon={<Upload className="h-4 w-4" />} onClick={() => file.current?.click()}>Upload audio</Button>}
        {hiddenInput(file, "audio/*", upload)}
        {clip && <Pill tone="cyan">{clip.seconds.toFixed(1)} s ready</Pill>}
      </div>
      {clip && <audio controls src={clip.url} className="h-9 w-full" />}
      {(rec.error || err) && <p role="alert" className="text-sm text-warn">{rec.error ?? err}</p>}
    </div>
  );
}

/** Fingerprint image upload. Browsers cannot read a laptop's built-in sensor; scanner exports are imported as images. */
export function FingerprintCapture({ onChange, status = "idle" }: { onChange: (blob: Blob | null) => void; status?: ScanStatus }) {
  const file = useRef<HTMLInputElement>(null);
  const [url, setUrl] = useState<string | null>(null);
  const pick = (f: File) => { setUrl(URL.createObjectURL(f)); onChange(f); };
  return (
    <div className="space-y-3">
      <ScanFrame status={status} aspect="1 / 1" className="mx-auto max-w-sm">
        {url ? <img src={url} alt="Fingerprint sample" className="h-full w-full object-contain" />
          : <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center text-sm text-mute"><Fingerprint className="h-10 w-10" /><p>Upload a fingerprint image exported from a compatible scanner.</p></div>}
      </ScanFrame>
      <div className="flex flex-wrap items-center justify-center gap-2">
        <Button variant="ghost" icon={<Upload className="h-4 w-4" />} onClick={() => file.current?.click()}>{url ? "Choose another image" : "Upload fingerprint image"}</Button>
        {url && <Button variant="ghost" icon={<RotateCcw className="h-4 w-4" />} onClick={() => { setUrl(null); onChange(null); }}>Clear</Button>}
        {hiddenInput(file, "image/*", pick)}
      </div>
    </div>
  );
}

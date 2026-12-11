import { useEffect, useMemo, useState } from "react";
import { Activity, AudioLines, ImagePlus, ShieldAlert } from "lucide-react";
import { api } from "../api";
import "./early-fusion.css";

type RefPair = { face?: File; voice?: File };
type ModelStatus = {
  status: string; model_ready: boolean; model_error?: string | null;
  face_extractor_ready: boolean; face_error?: string | null;
  ecapa_ready: boolean; ecapa_error?: string | null;
  feature_dimensions: Record<string, number>; threshold?: number | null;
  model_version?: string | null; research_mode: boolean; production_ready: boolean;
};

const MAX_FILE_BYTES = 12 * 1024 * 1024;

export default function EarlyFusionLab() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [refs, setRefs] = useState<RefPair[]>(Array.from({ length: 4 }, () => ({})));
  const [consent, setConsent] = useState(false);
  const [sessionId, setSessionId] = useState("");
  const [probeFace, setProbeFace] = useState<File>();
  const [probeVoice, setProbeVoice] = useState<File>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [enrollment, setEnrollment] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [facePreviews, setFacePreviews] = useState<string[]>([]);
  const [probePreview, setProbePreview] = useState("");

  useEffect(() => {
    let mounted = true;
    api.get<ModelStatus>("/early-fusion/status").then((response) => {
      if (mounted) setStatus(response.data);
    }).catch((reason) => {
      if (mounted) setError(reason.response?.data?.detail || "Could not load Early Fusion model status.");
    });
    return () => { mounted = false; };
  }, []);

  useEffect(() => {
    const urls = refs.map((row) => row.face ? URL.createObjectURL(row.face) : "");
    setFacePreviews(urls);
    return () => urls.forEach((url) => url && URL.revokeObjectURL(url));
  }, [refs]);

  useEffect(() => {
    if (!probeFace) { setProbePreview(""); return; }
    const url = URL.createObjectURL(probeFace);
    setProbePreview(url);
    return () => URL.revokeObjectURL(url);
  }, [probeFace]);

  const ready = !!status?.model_ready && !!status.face_extractor_ready && !!status.ecapa_ready;
  const complete = useMemo(() => refs.every((row) => !!row.face && !!row.voice), [refs]);
  const setRef = (index: number, key: keyof RefPair, file?: File) => {
    setError(""); setResult(null);
    if (file && file.size > MAX_FILE_BYTES) { setError("Each upload must be 12 MiB or smaller."); return; }
    setRefs((current) => current.map((row, i) => i === index ? { ...row, [key]: file } : row));
  };

  const enroll = async () => {
    setError(""); setResult(null);
    if (!ready) { setError("The trained Early Fusion package and both feature extractors must be ready first."); return; }
    if (!complete) { setError("Each of the four reference slots needs both its face image and matching voice recording."); return; }
    if (!consent) { setError("Confirm consent before sending biometric samples for local research enrollment."); return; }
    const form = new FormData();
    form.append("consent", "true");
    refs.forEach((row, index) => {
      form.append(`face_reference_${index + 1}`, row.face!, row.face!.name);
      form.append(`voice_reference_${index + 1}`, row.voice!, row.voice!.name);
    });
    setBusy(true);
    try {
      const response = await api.post("/early-fusion/enroll", form);
      setEnrollment(response.data); setSessionId(response.data.enrollment_session_id);
    } catch (reason: any) {
      setError(reason.response?.data?.detail || reason.message || "Research enrollment failed.");
    } finally { setBusy(false); }
  };

  const verify = async () => {
    setError(""); setResult(null);
    if (!sessionId) { setError("Enroll four paired references before verification."); return; }
    if (!probeFace || !probeVoice) { setError("Choose both a separate face probe and a voice probe."); return; }
    if (probeFace.size > MAX_FILE_BYTES || probeVoice.size > MAX_FILE_BYTES) { setError("Each upload must be 12 MiB or smaller."); return; }
    const form = new FormData();
    form.append("enrollment_session_id", sessionId);
    form.append("face_probe", probeFace, probeFace.name);
    form.append("voice_probe", probeVoice, probeVoice.name);
    setBusy(true);
    try { setResult((await api.post("/early-fusion/verify", form)).data); }
    catch (reason: any) { setError(reason.response?.data?.detail || reason.message || "Verification failed."); }
    finally { setBusy(false); }
  };

  return <section className="ef-page">
    <header className="ef-heading"><div><span className="eyebrow">FACE + ECAPA SPEAKER VERIFICATION</span><h2>Early Fusion</h2>
      <p>One research SVM compares a paired face and voice probe with four paired enrollment references.</p></div><Activity aria-hidden="true"/></header>
    <div className="ef-warning" role="note"><ShieldAlert/><div><b>Research / Demo Mode</b><span>This result is not application authentication or authorization. Participant selection and this research session do not prove identity. Production readiness is false.</span></div></div>
    <article className="panel ef-status">
      <div className="panel-head"><div><span className="eyebrow">MODEL STATUS</span><h3>{status?.status || "Checking model…"}</h3></div><Activity/></div>
      <div className="ef-status-grid">
        <span>Early Fusion SVM <b>{status?.model_ready ? "READY" : "UNAVAILABLE"}</b></span>
        <span>Face improved_v2 <b>{status?.face_extractor_ready ? "READY" : "UNAVAILABLE"}</b></span>
        <span>ECAPA-TDNN <b>{status?.ecapa_ready ? "READY" : "UNAVAILABLE"}</b></span>
        <span>Fused pair <b>{status?.feature_dimensions?.fused_pair?.toLocaleString() ?? "—"} values</b></span>
        <span>Validation threshold <b>{status?.threshold ?? "—"}</b></span>
        <span>Version <b>{status?.model_version ?? "Not trained"}</b></span>
      </div>
      {!ready && <p className="ef-subtle">{status?.model_error || status?.face_error || status?.ecapa_error || error || "The research model package has not been trained and installed."}</p>}
    </article>

    <article className="panel ef-enroll">
      <div className="panel-head"><div><span className="eyebrow">PAIRED ENROLLMENT</span><h3>Four references</h3></div><ImagePlus/></div>
      <p className="ef-subtle">For each slot, provide the matching face image and voice recording from one capture. Raw uploads are used temporarily for feature extraction and are not retained.</p>
      <div className="ef-reference-grid">{refs.map((row, index) => <div className="ef-reference" key={index}>
        <h4>Reference {index + 1}</h4>
        <label>Face image or video<input type="file" accept="image/*,video/*" onChange={(event) => setRef(index, "face", event.target.files?.[0])}/></label>
        {facePreviews[index] && (row.face?.type.startsWith("video/")
          ? <video className="ef-video-preview" src={facePreviews[index]} controls muted aria-label={`Face reference ${index + 1} preview`}/>
          : <img className="ef-preview" src={facePreviews[index]} alt={`Face reference ${index + 1} preview`}/>)}
        {row.face && <small>{row.face.name}</small>}
        <label>Matching voice WAV<input type="file" accept="audio/wav,audio/*" onChange={(event) => setRef(index, "voice", event.target.files?.[0])}/></label>
        {row.voice && <small>{row.voice.name} · {(row.voice.size / 1024).toFixed(0)} KB</small>}
      </div>)}</div>
      <label className="ef-consent"><input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)}/>
        I consent to these samples being processed locally for the Early Fusion research demo.</label>
      <button className="button primary" disabled={busy || !ready || !complete || !consent} onClick={enroll}>{busy ? "Processing references…" : "Enroll four paired references"}</button>
      {enrollment && <p className="ef-success" role="status">Four references stored. Mean templates ready. Research session: <code>{sessionId}</code></p>}
    </article>

    <article className="panel ef-verify">
      <div className="panel-head"><div><span className="eyebrow">PAIRED PROBE</span><h3>Verify face + voice</h3></div><AudioLines/></div>
      <p className="ef-subtle">Use a separate sample pair from the enrollment references. The API returns the actual classifier score and frozen validation threshold.</p>
      <div className="ef-probe-grid"><label>Face probe image or video<input type="file" accept="image/*,video/*" onChange={(event) => { setProbeFace(event.target.files?.[0]); setResult(null); }}/></label>
        {probePreview && (probeFace?.type.startsWith("video/")
          ? <video className="ef-video-preview" src={probePreview} controls muted aria-label="Face probe preview"/>
          : <img className="ef-preview" src={probePreview} alt="Face probe preview"/>)}
        <label>Voice probe recording<input type="file" accept="audio/wav,audio/*" onChange={(event) => { setProbeVoice(event.target.files?.[0]); setResult(null); }}/></label>
        {probeVoice && <small>{probeVoice.name} · {(probeVoice.size / 1024).toFixed(0)} KB</small>}</div>
      <button className="button secondary" disabled={busy || !ready || !sessionId || !probeFace || !probeVoice} onClick={verify}>{busy ? "Scoring paired probe…" : "Verify paired sample"}</button>
      {error && <p className="ef-error" role="alert">{error}</p>}
      {result && <div className={`ef-result ${result.decision === "ACCEPT" ? "accepted" : "rejected"}`} role="status">
        <b>{result.decision}</b><span>Score {Number(result.score).toFixed(6)} · threshold {Number(result.threshold).toFixed(6)}</span>
        <small>Face: {result.face_status} · Voice: {result.voice_status} · {result.model}</small>
      </div>}
    </article>
  </section>;
}

import { useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, Mic, MicOff, RotateCcw, ShieldCheck, Trash2 } from 'lucide-react';
import { api } from '../api';
import { useRecorder } from '../hooks/useRecorder';

type Clip = { wav: Blob; url: string; seconds: number };
type Props = { userId: string; displayName: string; sessionToken?: string; onEnrolled?: () => void; onRestartFaceVerification: (participantId?: string) => void };
const EMPTY: Array<Clip | null> = [null, null, null, null];

export default function VoiceEnrollmentPanel({ userId, displayName, sessionToken, onEnrolled, onRestartFaceVerification }: Props) {
  const recorder = useRecorder();
  const [clips, setClips] = useState<Array<Clip | null>>(EMPTY);
  const [activeSlot, setActiveSlot] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<any>(null);
  const [consent, setConsent] = useState(false);
  const [replace, setReplace] = useState(false);
  const [message, setMessage] = useState('');
  const [result, setResult] = useState<any>(null);
  const [sessionExpired, setSessionExpired] = useState(false);
  const clipsRef = useRef<Array<Clip | null>>(clips);
  const allReady = clips.length === 4 && clips.every(Boolean);
  const auth = sessionToken ? { headers: { 'X-Voice-Session': sessionToken } } : undefined;
  const headers = useMemo(() => auth, [sessionToken]);

  useEffect(() => {
    if (!sessionToken) { setStatus(null); setSessionExpired(false); return; }
    let mounted = true;
    api.get('/voice/enrollment', headers).then(r => { if (mounted) setStatus(r.data); })
      .catch(e => { if (mounted) { setStatus(null); setMessage(e.response?.data?.detail || 'Voice session expired. Verify your face again.'); if (e.response?.status === 401) setSessionExpired(true); } });
    return () => { mounted = false; };
  }, [sessionToken]);

  useEffect(() => { clipsRef.current = clips; }, [clips]);
  useEffect(() => () => { clipsRef.current.forEach(c => c && URL.revokeObjectURL(c.url)); }, []);

  const setClip = (index: number, clip: Clip | null) => setClips(current => {
    const next = [...current];
    if (next[index]) URL.revokeObjectURL(next[index]!.url);
    next[index] = clip;
    return next;
  });

  const start = async (index: number) => {
    if (!sessionToken || sessionExpired) { setMessage('Complete an accepted face verification first to authenticate this participant.'); return; }
    setMessage(''); setResult(null); setActiveSlot(index); await recorder.start();
  };

  const stop = async () => {
    try {
      const recording = await recorder.stop();
      setActiveSlot(null);
      if (recording.seconds < 3 || recording.seconds > 8) {
        URL.revokeObjectURL(recording.url);
        setMessage(`Recording was ${recording.seconds.toFixed(1)} seconds. Each sample must be 3–8 seconds; record this slot again.`);
        return;
      }
      setClip(activeSlot ?? 0, recording);
      setMessage(`Sample ${Number(activeSlot) + 1} captured (${recording.seconds.toFixed(1)} seconds).`);
    } catch {
      setActiveSlot(null);
      setMessage('Recording could not be finalized. Please try again.');
    }
  };

  const submit = async () => {
    if (!sessionToken || sessionExpired || !allReady || !consent || busy || (status?.gallery_exists && !replace)) return;
    setBusy(true); setMessage(''); setResult(null);
    const body = new FormData();
    body.append('consent', 'true');
    clips.forEach((clip, index) => body.append(`sample_${index + 1}`, clip!.wav, `voice-${index + 1}.wav`));
    if (replace) body.append('replace_existing', 'true');
    try {
      const { data } = await api.post('/voice/enrollment', body, headers);
      // The browser only keeps microphone blobs long enough to submit them.
      // Preserve them on failure for retry, but release them after success.
      clips.forEach(clip => clip && URL.revokeObjectURL(clip.url));
      setClips(EMPTY);
      setResult(data); setMessage('Four distinct ECAPA references and the normalized mean template were stored. Raw recordings were discarded by the backend.');
      setStatus({ ...data, enrolled: true, gallery_exists: true, participant_id: userId, reference_count: 4,
        mean_template_ready: true, status: 'ready', model_version: data.model_version,
        enrolled_at: data.enrolled_at, re_enrollment_requires_explicit_confirmation: true });
      setSessionExpired(false);
      onEnrolled?.();
    } catch (e: any) {
      // Keep all clips in the UI so the participant can retry or replace a failing sample.
      setMessage(e.response?.data?.detail || e.message || 'Voice enrollment failed. Your recordings remain available for retry.');
      if (e.response?.status === 401) setSessionExpired(true);
    } finally { setBusy(false); }
  };

  return <section className="voice-enrollment-card">
    <div className="voice-enrollment-heading"><div><span className="eyebrow">PRIVATE SPEAKER GALLERY</span><h3>Voice Enrollment — Register Voice</h3></div><ShieldCheck size={20}/></div>
    <p className="muted">Account: <b>{displayName}</b> <code>{userId}</code>. Record exactly four distinct 3–8 second clips. The backend derives the account from your authenticated server session.</p>
    {!sessionToken && <div className="voice-enrollment-notice" role="status">Authenticate first: complete an accepted face verification for this participant. Participant selection alone does not grant access.</div>}
    {status?.gallery_exists && <div className="voice-enrollment-notice" role="status">{status.status === 'legacy' ? `LEGACY GALLERY · ${status.reference_count}/4 references · mean template NOT READY. The old gallery remains intact until a validated four-reference replacement succeeds.` : `Saved references: ${status.reference_count} · Mean template: ${status.mean_template_ready ? 'READY' : 'NOT READY'}. Re-enrollment requires explicit replacement confirmation.`}</div>}
    {sessionExpired && <div className="voice-enrollment-error" role="alert">The server session expired. Your enrolled voice gallery is preserved. Verify the face again to continue.</div>}
    <div className="voice-clip-grid">{clips.map((clip, index) => <article className="voice-clip-card" key={index}>
      <div><span className="eyebrow">REFERENCE {index + 1}</span><strong>{clip ? `${clip.seconds.toFixed(1)} sec · READY` : 'Not recorded'}</strong></div>
      {clip && <audio controls src={clip.url} aria-label={`Replay voice reference ${index + 1}`} />}
      <div className="voice-clip-actions">{recorder.state === 'live' && activeSlot === index
        ? <button className="button danger" type="button" onClick={() => void stop()}><MicOff size={14}/> Stop · {recorder.seconds.toFixed(1)}s</button>
        : <button className="button secondary" type="button" disabled={recorder.state === 'live' || !sessionToken || sessionExpired} onClick={() => void start(index)}><Mic size={14}/>{clip ? 'Retake' : 'Record'}</button>}
        {clip && <><button className="button ghost" type="button" onClick={() => void start(index)} disabled={recorder.state === 'live' || !sessionToken || sessionExpired}><RotateCcw size={14}/> Replace</button><button className="button ghost" type="button" onClick={() => setClip(index, null)} disabled={recorder.state === 'live'}><Trash2 size={14}/> Remove</button></>}
      </div>
      {clip && <div className="clip-ready"><CheckCircle2 size={14}/> Duration accepted; server performs exported quality validation.</div>}
    </article>)}</div>
    {recorder.error && <p className="voice-enrollment-error" role="alert">{recorder.error}</p>}
    <label className="voice-consent-check"><input type="checkbox" checked={consent} onChange={e => setConsent(e.target.checked)}/><span>I explicitly consent to local voice-biometric feature extraction and private gallery storage for this research demo.</span></label>
    {status?.gallery_exists && <label className="voice-consent-check"><input type="checkbox" checked={replace} onChange={e => setReplace(e.target.checked)}/><span>I explicitly confirm replacement of this account’s existing private gallery.</span></label>}
    <button className="button primary" type="button" disabled={!sessionToken || sessionExpired || !allReady || !consent || busy || (status?.gallery_exists && !replace)} onClick={() => void submit()}>{busy ? 'Validating and enrolling…' : status?.gallery_exists ? 'Confirm Four-Reference Replacement' : 'Enroll Four Voice References'}</button>
    {sessionExpired && <button className="button secondary" type="button" onClick={() => onRestartFaceVerification(userId)}>Restart Face Verification</button>}
    {(message || result) && <div className="voice-enrollment-result" role="status">{message}{result && <small>Saved references: {result.reference_count} · Mean template: {result.mean_template_ready ? 'READY' : 'NOT READY'} · Model: {result.model_version} · Raw audio retained: No</small>}</div>}
  </section>;
}

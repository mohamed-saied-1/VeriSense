import { useEffect, useState } from 'react';
import { AudioLines, ShieldAlert, ShieldCheck } from 'lucide-react';
import { api } from '../api';
import { VoiceCapture } from './BiometricHUD';

type Props = {
  sessionToken?: string;
  participantId?: string;
  displayName?: string;
  onNavigate: (page: string) => void;
  onRestartFaceVerification: (participantId?: string) => void;
};

const FIXED_TARGETS: Record<string, { page: string; label: string }> = {
  dashboard: { page: 'Overview', label: 'Dashboard' },
  analytics: { page: 'Analytics', label: 'Read-only Analytics' },
  profile: { page: 'Profile', label: 'Participant Profile' },
  reports: { page: 'Reports', label: 'Reports' },
  history: { page: 'History', label: 'Verification History' },
};

export default function VoiceCommandDemo({ sessionToken, participantId, displayName, onNavigate, onRestartFaceVerification }: Props) {
  const [speakerAudio, setSpeakerAudio] = useState<File | null>(null);
  const [commandAudio, setCommandAudio] = useState<File | null>(null);
  const [speaker, setSpeaker] = useState<any>(null);
  const [preview, setPreview] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [expired, setExpired] = useState(false);

  useEffect(() => {
    setSpeakerAudio(null); setCommandAudio(null); setSpeaker(null); setPreview(null);
    setResult(null); setError(''); setExpired(false);
  }, [sessionToken, participantId]);

  const showError = (e: any, fallback: string) => {
    const detail = e.response?.data?.detail;
    if (e.response?.status === 401 && String(detail || '').toLowerCase().includes('voice session')) setExpired(true);
    if (e.response?.status === 401 && String(detail || '').toLowerCase().includes('speaker verification')) setSpeaker(null);
    setError(typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map((x: any) => `${x.loc?.at(-1) || 'request'}: ${x.msg}`).join('; ') : e.message || fallback);
  };

  const verifySpeaker = async () => {
    if (!speakerAudio || !sessionToken || busy) return;
    setBusy(true); setError(''); setSpeaker(null); setCommandAudio(null); setPreview(null); setResult(null); setExpired(false);
    const body = new FormData(); body.append('file', speakerAudio, speakerAudio.name);
    try {
      const response = (await api.post('/voice/verify', body, { headers: { 'X-Voice-Session': sessionToken } })).data;
      setSpeaker(response);
      if (response.decision !== 'ACCEPTED') setError(response.reason || 'Speaker verification rejected. Record a new verification sample.');
    } catch (e: any) { showError(e, 'Speaker verification failed.'); }
    finally { setBusy(false); }
  };

  const submitPreview = async () => {
    if (!commandAudio || !sessionToken || !speaker?.accepted || busy) return;
    setBusy(true); setError(''); setPreview(null); setResult(null); setExpired(false);
    const body = new FormData(); body.append('file', commandAudio, commandAudio.name);
    try {
      setPreview((await api.post('/voice/commands/preview', body,
        { headers: { 'X-Voice-Session': sessionToken } })).data);
    } catch (e: any) { showError(e, 'Command preview failed.'); }
    finally { setBusy(false); }
  };

  const confirm = async () => {
    const actionId = preview?.action?.action_id;
    const target = FIXED_TARGETS[preview?.action?.target_key];
    if (!actionId || !target || preview?.action?.operation !== 'read' || !sessionToken || busy) return;
    setBusy(true); setError('');
    try {
      const response = (await api.post('/voice/commands/confirm',
        { action_id: actionId, confirmed: true },
        { headers: { 'X-Voice-Session': sessionToken } })).data;
      setResult(response); setPreview(null);
      const confirmedTarget = FIXED_TARGETS[response?.action?.target_key];
      if (confirmedTarget && response?.action?.operation === 'read'
          && response?.action?.target_key === preview?.action?.target_key) onNavigate(confirmedTarget.page);
      else setError('The backend response was outside the fixed read-only destination map. No navigation occurred.');
    } catch (e: any) { showError(e, 'Action confirmation failed.'); }
    finally { setBusy(false); }
  };

  const cancel = async () => {
    const actionId = preview?.action?.action_id;
    if (!actionId || !sessionToken || busy) return;
    setBusy(true); setError('');
    try {
      const response = (await api.post('/voice/commands/cancel', { action_id: actionId },
        { headers: { 'X-Voice-Session': sessionToken } })).data;
      setResult(response); setPreview(null);
    } catch (e: any) { showError(e, 'Cancellation failed.'); }
    finally { setBusy(false); }
  };

  const target = FIXED_TARGETS[preview?.action?.target_key];
  return <section className="panel form-panel">
    <div className="panel-head"><div><span className="eyebrow">FROZEN WHISPER-TINY EN Â· DEMO MODE</span><h3>Voice command preview</h3></div><AudioLines/></div>
    <p className="muted">Speaker verification and command recognition are separate stages. The longer sample verifies the speaker first; a short command is sent to Whisper only after the backend grants speaker authorization. Open-set calibration is NOT READY, so every allowed read-only navigation still requires explicit confirmation.</p>
    {sessionToken ? <p className="voice-enrollment-notice">Session owner: <b>{displayName || participantId}</b> Â· {participantId}</p>
      : <p className="voice-enrollment-notice">No authenticated server session. Verify the participant's face first.</p>}

    <div className="voice-stage">
      <h4>1 · Speaker Verification</h4>
      <p className="muted">Record a separate 3–8 second sample. ECAPA applies its packaged preprocessing and speaker threshold. Recording alone does not authorize commands.</p>
      <VoiceCapture key={`speaker-${sessionToken || 'none'}-${participantId || 'none'}`} minDurationSeconds={3} maxDurationSeconds={8} allowUpload={false} purposeLabel="Record speaker verification sample"
        onCapture={(_, file) => { setSpeakerAudio(file); setSpeaker(null); setCommandAudio(null); setPreview(null); setResult(null); setError(''); }} />
      <button className="button secondary" disabled={!sessionToken || !speakerAudio || busy} onClick={() => void verifySpeaker()}>{busy ? 'Verifying speaker…' : 'Verify Speaker'}</button>
      {speaker && <div className={`voice-command-result ${speaker.accepted ? 'is-accepted' : 'is-rejected'}`} role="status">
        {speaker.accepted ? <ShieldCheck/> : <ShieldAlert/>}<div><b>Speaker {speaker.decision}</b><p>{speaker.reason}</p>
          <small>Model: {speaker.model_version} · Score: {speaker.mean_score} · Threshold: {speaker.threshold} · Gallery: {speaker.gallery_size} references</small>
          {speaker.accepted && <p>Speaker authorization expires: {speaker.speaker_authorization_expires_at}</p>}
        </div>
      </div>}
    </div>

    <div className="voice-stage">
      <h4>2 · Short Voice Command</h4>
      <p className="muted">Whisper accepts 0.25–6 seconds of valid command audio at 16 kHz; browser audio is resampled by the existing command runtime. This stage never performs speaker authentication.</p>
      <VoiceCapture key={`command-${sessionToken || 'none'}-${participantId || 'none'}-${speaker?.speaker_authorization_expires_at || 'locked'}`} minDurationSeconds={0.25} maxDurationSeconds={6} allowUpload={false} purposeLabel="Record a short command (0.25–6 seconds)"
        onCapture={(_, file) => { setCommandAudio(file); setPreview(null); setResult(null); setError(''); }} />
      <button className="button secondary" disabled={!sessionToken || !speaker?.accepted || !commandAudio || busy} onClick={() => void submitPreview()}>{busy ? 'Recognizing command…' : 'Preview command'}</button>
      {!speaker?.accepted && <small className="muted">Complete successful speaker verification before recording and submitting a command.</small>}
    </div>

    {error && <p className="voice-enrollment-error" role="alert">{error}</p>}
    {expired && <button className="button secondary" onClick={() => onRestartFaceVerification(participantId)}>Restart Face Verification</button>}
    {preview && <div className="voice-command-result" role="status">
      {preview.outcome === 'confirmation_required' || preview.outcome === 'denied' ? <ShieldAlert/> : <ShieldCheck/>}
      <div><b>{preview.recognized_command || preview.outcome}</b><p>{preview.reason}</p>
        {preview.outcome === 'confirmation_required' && <>
          <p><b>Interpreted phrase:</b> {preview.command_phrase}</p>
          <p><b>Exact destination:</b> {target?.label || 'Unsupported target'}</p>
          <p><b>Operation:</b> read-only {preview.action?.action_type}</p>
          <small>Speaker authorization valid until {preview.speaker_authorization_expires_at} · Phrase score: {preview.score_type}. Not a probability.</small>
          <div className="voice-clip-actions">
            <button className="button primary" disabled={busy || preview.action?.operation !== 'read' || !target} onClick={() => void confirm()}>Confirm navigation</button>
            <button className="button ghost" disabled={busy} onClick={() => void cancel()}>Cancel</button>
          </div>
        </>}
        {preview.outcome === 'unknown_phrase' && <strong>UNKNOWN_PHRASE rejected; no action can be confirmed.</strong>}
      </div>
    </div>}
    {result && <p className="voice-enrollment-result" role="status">{result.outcome === 'cancelled' ? 'Navigation cancelled. ' : `Confirmed server action: ${result.command_id}. `}{result.reason}</p>}
    <p className="fineprint">Demo Mode only. No arbitrary URL, operating-system command, account change, or sensitive state-changing operation is allowed.</p>
  </section>;
}

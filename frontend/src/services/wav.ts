/** Browser recordings (webm/opus) -> 16 kHz mono 16-bit PCM WAV, the format the backend decodes. */
export async function toWav16k(recording: Blob): Promise<Blob> {
  const ctx = new AudioContext();
  const decoded = await ctx.decodeAudioData(await recording.arrayBuffer());
  await ctx.close();
  const sr = 16000;
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * sr)), sr);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start();
  const mono = (await off.startRendering()).getChannelData(0);
  return encodeWav(mono, sr);
}

export function encodeWav(samples: Float32Array, sr: number): Blob {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => { const c = Math.max(-1, Math.min(1, s)); v.setInt16(44 + i * 2, c < 0 ? c * 0x8000 : c * 0x7fff, true); });
  return new Blob([buf], { type: "audio/wav" });
}

/** Downsampled peak envelope of an audio blob, for drawing a static waveform. */
export async function waveformPeaks(blob: Blob, buckets = 160): Promise<Float32Array> {
  const ctx = new AudioContext();
  try {
    const d = await ctx.decodeAudioData(await blob.arrayBuffer());
    const ch = d.getChannelData(0);
    const size = Math.max(1, Math.floor(ch.length / buckets));
    const out = new Float32Array(buckets);
    for (let i = 0; i < buckets; i++) { let m = 0; for (let j = i * size; j < Math.min(ch.length, (i + 1) * size); j++) m = Math.max(m, Math.abs(ch[j])); out[i] = m; }
    return out;
  } finally { await ctx.close(); }
}

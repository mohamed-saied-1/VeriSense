import {useEffect,useState} from 'react';
import {api} from '../api';

type Modality='face'|'voice'|'fingerprint';
type Report={modality:Modality;profile:string;feature_dimension:number;quality:Record<string,any>;previews?:Record<string,string>;waveforms?:Record<string,any>};

function Plot({values,label,color='#168ee8'}:{values:number[];label:string;color?:string}){
 if(!values?.length)return null;
 const lo=Math.min(...values),hi=Math.max(...values),range=Math.max(hi-lo,1e-8);
 const points=values.map((v,i)=>`${(i/(values.length-1||1))*100},${95-((v-lo)/range)*85}`).join(' ');
 return <div className="preprocess-plot"><small>{label}</small><svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label={label}><polyline points={points} fill="none" stroke={color} strokeWidth="1.6" vectorEffect="non-scaling-stroke"/></svg></div>
}

export default function PreprocessingPreview({modality,file}:{modality:Modality;file?:File}){
 const [report,setReport]=useState<Report>(),[error,setError]=useState(''),[loading,setLoading]=useState(false);
 useEffect(()=>{
  if(!file){setReport(undefined);setError('');return}
  const controller=new AbortController(),body=new FormData();body.append('file',file);
  setLoading(true);setError('');setReport(undefined);
  api.post(`/preprocess/${modality}?profile=improved_v2`,body,{signal:controller.signal})
   .then(({data})=>setReport(data))
   .catch((e:any)=>{if(e.name!=='CanceledError')setError(e.response?.data?.detail||e.message||'Preprocessing preview failed.')})
   .finally(()=>{if(!controller.signal.aborted)setLoading(false)});
  return()=>controller.abort();
 },[modality,file]);
 if(!file)return null;
 return <section className="preprocess-preview" aria-live="polite">
  <div className="preprocess-title"><span>SERVER PREPROCESSING PREVIEW</span><small>{loading?'ANALYZING':report?`${report.feature_dimension} FEATURES`:'WAITING'}</small></div>
  {error&&<p className="preprocess-error">{error}</p>}
  {report&&<>
   <div className="preprocess-quality"><b>{report.profile}</b><span>{report.quality?.warnings?.length?report.quality.warnings.length+' review warning(s)':'No configured quality warnings'}</span></div>
   {!!report.quality?.warnings?.length&&<ul className="preprocess-warnings">{report.quality.warnings.map((w:string,i:number)=><li key={i}>{w}</li>)}</ul>}
   {report.previews&&<div className="preprocess-images">{Object.entries(report.previews).map(([name,src])=><figure key={name}><img src={src} alt={`${modality} ${name.replace(/_/g,' ')} from backend processing`}/><figcaption>{name.replace(/_/g,' ')}</figcaption></figure>)}</div>}
   {report.waveforms&&<div className="preprocess-audio-plots">
    <Plot values={report.waveforms.original} label="Mono, DC-corrected 16 kHz waveform" color="#587aa8"/>
    <Plot values={report.waveforms.cleaned} label="VAD-trimmed waveform" color="#168ee8"/>
    <Plot values={report.waveforms.zcr} label="ZCR by frame" color="#745eb8"/>
    <Plot values={report.waveforms.rms} label="RMS by frame" color="#16a7bd"/>
    <div className="preprocess-vad"><b>Detected active regions</b><span>{report.waveforms.vad_regions_seconds?.length?report.waveforms.vad_regions_seconds.map((r:number[])=>`${r[0].toFixed(2)}–${r[1].toFixed(2)} s`).join(', '):'No active regions'}</span></div>
    {report.previews?.mfcc&&<figure className="preprocess-mfcc"><img src={report.previews.mfcc} alt="MFCC coefficient heatmap computed by backend"/><figcaption>MFCC coefficients by frame</figcaption></figure>}
   </div>}
   <details className="preprocess-metadata"><summary>Processing measurements</summary><pre>{JSON.stringify(report.quality,null,2)}</pre></details>
  </>}
 </section>
}

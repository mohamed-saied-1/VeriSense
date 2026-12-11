import {useEffect,useState} from 'react';
import {AlertTriangle,Fingerprint,LockKeyhole,Upload} from 'lucide-react';
import {api} from '../api';

type ModelState={available:boolean;status:string;reason?:string;model_id?:string;version?:string;model_variant?:string;embedding_dimension?:number;threshold?:number;validation?:Record<string,number>;test?:Record<string,number>;checkpoint_sha256?:string;svm_sha256?:string;checkpoint_license_verified?:boolean;checkpoint_license_warning?:string;demo_mode?:boolean;production_ready?:boolean;calibration_readiness?:string};
type GalleryState={enrolled:boolean;reference_count:number;mean_template_status:string;status:string;aggregation_strategy?:string;model_id?:string};
type Decision={decision:string;score:number;threshold:number;model_id:string;model_version:string;reason:string;reference_count:number;demo_mode:boolean};
const labels=['Reference 1','Reference 2','Reference 3','Reference 4'];

function ImagePreview({file,alt}:{file?:File;alt:string}){
 const [url,setUrl]=useState('');
 useEffect(()=>{if(!file){setUrl('');return}const value=URL.createObjectURL(file);setUrl(value);return()=>URL.revokeObjectURL(value)},[file]);
 return url?<img src={url} alt={alt} style={{display:'block',maxWidth:'170px',maxHeight:'115px',objectFit:'contain',marginTop:'8px'}}/>:null;
}

function errorMessage(error:unknown){
 const value=error as {response?:{data?:{detail?:{message?:string}|string}}};
 const detail=value.response?.data?.detail;
 if(typeof detail==='string')return detail;
 return detail?.message||'The fingerprint request failed. Check the image and backend status, then retry.';
}

export default function DeepPrintFingerprintLab({people}:{people:{user_id:string;display_name:string}[]}){
 const [model,setModel]=useState<ModelState>(),[user,setUser]=useState(''),[gallery,setGallery]=useState<GalleryState>(),[refs,setRefs]=useState<(File|undefined)[]>([undefined,undefined,undefined,undefined]),[probe,setProbe]=useState<File>(),[consent,setConsent]=useState(false),[replace,setReplace]=useState(false),[busy,setBusy]=useState(false),[message,setMessage]=useState(''),[decision,setDecision]=useState<Decision>();
 useEffect(()=>{let live=true;api.get('/fingerprint/deepprint/status').then(({data})=>live&&setModel(data)).catch(()=>live&&setModel({available:false,status:'MODEL_UNAVAILABLE',reason:'DeepPrint status API is unavailable.'}));return()=>{live=false}},[]);
 useEffect(()=>{let live=true;setGallery(undefined);setDecision(undefined);setMessage('');if(user)api.get('/fingerprint/deepprint/enrollment',{params:{user_id:user}}).then(({data})=>live&&setGallery(data)).catch(error=>live&&setMessage(errorMessage(error)));return()=>{live=false}},[user]);
 const distinctCount=new Set(refs.filter((file):file is File=>Boolean(file)).map(file=>`${file.name}:${file.size}:${file.lastModified}`)).size;
 const duplicate=refs.filter(Boolean).length!==distinctCount;
 const submitEnrollment=async()=>{
  if(!consent||!user||refs.some(file=>!file)||duplicate)return;
  if(gallery?.enrolled&&(!replace||!window.confirm('Replace the existing four-reference fingerprint gallery for this participant? The current gallery remains available if this enrollment fails.')))return;
  setBusy(true);setMessage('');setDecision(undefined);
  try{const body=new FormData();body.append('user_id',user);body.append('consent','true');body.append('replace_existing',String(Boolean(gallery?.enrolled&&replace)));refs.forEach((file,index)=>body.append(`reference_${index+1}`,file!));const {data}=await api.post('/fingerprint/deepprint/enrollment',body);setGallery({enrolled:true,reference_count:data.reference_count,mean_template_status:data.mean_template_status,status:'ready',aggregation_strategy:data.aggregation_strategy,model_id:data.model_id});setMessage(`Enrollment saved: ${data.reference_count} private references; mean template ${data.mean_template_status}.`);setRefs([undefined,undefined,undefined,undefined]);setConsent(false);setReplace(false)}catch(error){setMessage(errorMessage(error))}finally{setBusy(false)}
 };
 const submitVerification=async()=>{
  if(!user||!probe)return;setBusy(true);setMessage('');setDecision(undefined);
  try{const body=new FormData();body.append('user_id',user);body.append('file',probe);const {data}=await api.post('/fingerprint/deepprint/verify',body);setDecision(data)}catch(error){setMessage(errorMessage(error))}finally{setBusy(false)}
 };
 const setReference=(index:number,file?:File)=>{const next=[...refs];next[index]=file;setRefs(next);setMessage('');setDecision(undefined)};
 return <section className="panel form-panel">
  <div className="panel-head"><div><span className="eyebrow">INDEPENDENT FINGERPRINT MODULE</span><h3>DeepPrint Fingerprint Lab</h3></div><Fingerprint/></div>
  <div className="privacy-card"><AlertTriangle/><div><b>{model?.status||'CHECKING MODEL STATUS'}</b><p>{model?.reason||'Checking the local frozen encoder and trained SVM.'}</p></div></div>
  <p className="muted">Demo Mode uses the selected participant record. It is not authenticated identity proof. DeepPrint weights remain frozen; the verifier is a validation-selected classical SVM. The small U.are.U sample evaluation is exploratory.</p>
  {model?.checkpoint_license_warning&&<p className="local-error">Checkpoint usage terms are unresolved: {model.checkpoint_license_warning}</p>}
  {model?.available&&<div className="result-card"><b>{model.model_variant} · {model.version}</b><p>Embedding {model.embedding_dimension}-D · threshold {model.threshold?.toFixed(6)} · {model.calibration_readiness}</p><p>Validation HTER {((model.validation?.hter||0)*100).toFixed(2)}% · test HTER {((model.test?.hter||0)*100).toFixed(2)}%</p><small>Checkpoint SHA-256: {model.checkpoint_sha256}</small></div>}
  <label>Participant<select value={user} onChange={event=>{setUser(event.target.value);setRefs([undefined,undefined,undefined,undefined]);setProbe(undefined);setConsent(false);setReplace(false)}}><option value="">Select participant</option>{people.map(person=><option key={person.user_id} value={person.user_id}>{person.display_name} · {person.user_id}</option>)}</select></label>
  {user&&<p className="fineprint">Saved gallery: VOICE/face data are not used here. Fingerprint gallery: {gallery?.enrolled?`${gallery.reference_count} stored · MEAN TEMPLATE ${gallery.mean_template_status}`:'not enrolled'}.</p>}
  <div className="divider"/><h3>Four-reference enrollment</h3><p className="muted">Choose four distinct images of the same finger. The backend stores only extracted features and a mean template; uploaded image bytes are discarded after scoring.</p>
  <div className="form-grid">{labels.map((label,index)=><div className="dropzone" key={label}><label><input type="file" accept="image/*" onChange={event=>setReference(index,event.target.files?.[0])}/><Upload/><b>{refs[index]?'Replace '+label:label}</b><small>{refs[index]?.name||'Select fingerprint image'}</small></label><ImagePreview file={refs[index]} alt={`${label} preview`}/>{refs[index]&&<button type="button" className="button ghost" onClick={()=>setReference(index,undefined)}>Remove</button>}</div>)}</div>
  {duplicate&&<p className="local-error">Each reference must be a different image file.</p>}
  <label className="fineprint"><input type="checkbox" checked={consent} onChange={event=>setConsent(event.target.checked)}/> I consent to this local fingerprint research enrollment.</label>
  {gallery?.enrolled&&<label className="fineprint"><input type="checkbox" checked={replace} onChange={event=>setReplace(event.target.checked)}/> Replace the existing {gallery.reference_count}-reference gallery after the new enrollment passes validation.</label>}
  <button type="button" className="button primary" onClick={submitEnrollment} disabled={!model?.available||!user||!consent||refs.some(file=>!file)||duplicate||busy||(Boolean(gallery?.enrolled)&&!replace)}>{busy?'Processing…':gallery?.enrolled?'Replace fingerprint gallery':'Enroll four references'}</button>
  <div className="divider"/><h3>Fingerprint verification</h3><label className="dropzone"><input type="file" accept="image/*" onChange={event=>{setProbe(event.target.files?.[0]);setDecision(undefined);setMessage('')}}/><Upload/><b>Choose a separate probe image</b><small>{probe?.name||'Select fingerprint image'}</small></label><ImagePreview file={probe} alt="Fingerprint probe preview"/>
  <button type="button" className="button secondary" onClick={submitVerification} disabled={!model?.available||!user||!gallery?.enrolled||!probe||busy}>{busy?'Verifying…':'Verify fingerprint'}</button>
  {decision&&<div className={decision.decision==='ACCEPTED'?'result-card success':'result-card error'}><b>{decision.decision}</b><p>Score {decision.score.toFixed(6)} · threshold {decision.threshold.toFixed(6)}</p><p>{decision.reason}</p><small>{decision.model_id} · {decision.model_version} · {decision.reference_count} references · Demo Mode</small></div>}
  {message&&<p role="status" className="muted">{message}</p>}
  <p className="fineprint"><LockKeyhole size={13}/> Participant selection is for a local academic demo, not secure authentication. No DeepPrint result authorizes access or changes application permissions.</p>
 </section>
}

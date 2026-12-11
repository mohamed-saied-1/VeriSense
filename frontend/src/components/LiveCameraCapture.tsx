import {useCallback,useEffect,useRef,useState} from 'react';
import {Camera,CameraOff,ScanFace} from 'lucide-react';
import {api} from '../api';

export type LiveVerificationState='idle'|'searching'|'detected'|'locked'|'verifying'|'accepted'|'rejected'|'error';
type Props={userId:string;userName:string;state:LiveVerificationState;onState:(state:LiveVerificationState)=>void;onResult:(result:any)=>void};
type Box={x:number;y:number;width:number;height:number};
const statusText:Record<LiveVerificationState,string>={idle:'CAMERA STOPPED',searching:'SEARCHING FOR FACE',detected:'FACE DETECTED',locked:'FACE LOCKED',verifying:'CAPTURED · VERIFYING',accepted:'ACCEPTED · VERIFIED',rejected:'REJECTED · VERIFIED',error:'VERIFICATION ERROR'};

export default function LiveCameraCapture({userId,userName,state,onState,onResult}:Props){
 const video=useRef<HTMLVideoElement>(null),streamRef=useRef<MediaStream|null>(null),cancelRef=useRef(false),runningRef=useRef(false);
 const callbackRef=useRef({onState,onResult});callbackRef.current={onState,onResult};
 const [stream,setStream]=useState<MediaStream|null>(null),[devices,setDevices]=useState<MediaDeviceInfo[]>([]),[deviceId,setDeviceId]=useState(''),[error,setError]=useState(''),[scanNote,setScanNote]=useState('Open the camera to begin automatic face verification.');
 const setStage=useCallback((next:LiveVerificationState)=>{callbackRef.current.onState(next)},[]);
 const stopTracks=useCallback(()=>{cancelRef.current=true;runningRef.current=false;streamRef.current?.getTracks().forEach(track=>track.stop());streamRef.current=null;setStream(null)},[]);
 useEffect(()=>()=>{cancelRef.current=true;streamRef.current?.getTracks().forEach(track=>track.stop());streamRef.current=null},[]);
 useEffect(()=>{let alive=true;const media=navigator.mediaDevices;const refresh=async()=>{try{const all=await media.enumerateDevices();if(alive)setDevices(all.filter(item=>item.kind==='videoinput'))}catch{if(alive)setDevices([])}};if(media){void refresh();media.addEventListener?.('devicechange',refresh)}return()=>{alive=false;media?.removeEventListener?.('devicechange',refresh)}},[]);

 const startCamera=useCallback(async(requestId=deviceId)=>{
  setError('');callbackRef.current.onResult(null);stopTracks();setScanNote('Requesting browser camera permission…');
  if(!navigator.mediaDevices?.getUserMedia){setError('Camera access is unavailable in this browser or page context. Use localhost or HTTPS.');setScanNote('Camera unavailable.');setStage('error');return}
  try{
   const next=await navigator.mediaDevices.getUserMedia({video:requestId?{deviceId:{exact:requestId},width:{ideal:1280},height:{ideal:720}}:{facingMode:'user',width:{ideal:1280},height:{ideal:720}},audio:false});
   streamRef.current=next;setStream(next);setDevices((await navigator.mediaDevices.enumerateDevices()).filter(item=>item.kind==='videoinput'));
   const actual=next.getVideoTracks()[0]?.getSettings().deviceId;if(actual)setDeviceId(actual);
   setScanNote('Camera ready. Automatic face scanning has started.');setStage('searching');
  }catch(e:any){const messages:Record<string,string>={NotAllowedError:'Camera permission denied. Allow camera access in browser site settings.',NotFoundError:'No camera was found on this device.',NotReadableError:'The camera is already in use or could not be read.',OverconstrainedError:'The selected camera is unavailable. Choose another camera.',SecurityError:'Camera access is blocked. Open VeriSense on localhost or HTTPS.'};setError(messages[e?.name]||`Camera initialization failed: ${e?.message||'unknown device error'}`);setScanNote('Camera could not be opened.');setStage('error')}
 },[deviceId,setStage,stopTracks]);

 useEffect(()=>{
  const element=video.current;if(!stream||!element)return;
  cancelRef.current=false;streamRef.current=stream;
  element.srcObject=stream;
  void element.play().then(()=>setScanNote('Scanning for a centered, stable face…')).catch(()=>{setError('Camera opened, but video playback failed.');setStage('error')});
  return()=>{cancelRef.current=true;runningRef.current=false;stream.getTracks().forEach(track=>track.stop());if(element)element.srcObject=null;if(streamRef.current===stream)streamRef.current=null};
 },[stream,setStage]);

 useEffect(()=>{
  if(!stream)return;
  let cancelled=false, timer=0;
  let history:Box[]=[];
  let mustLeave=false, emptyFrames=0, cooldownUntil=0;
  const frameBlob=async(quality:number):Promise<Blob|null>=>{
   const el=video.current;if(!el||el.readyState<2||el.videoWidth<64||el.videoHeight<64)return null;
   const canvas=document.createElement('canvas');canvas.width=el.videoWidth;canvas.height=el.videoHeight;
   const ctx=canvas.getContext('2d');if(!ctx)return null;ctx.drawImage(el,0,0,canvas.width,canvas.height);
   return await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',quality));
  };
  const isStable=(boxes:Box[])=>{
   if(boxes.length<4)return false;const recent=boxes.slice(-4),el=video.current;if(!el)return false;
   const centers=recent.map(b=>({x:(b.x+b.width/2)/el.videoWidth,y:(b.y+b.height/2)/el.videoHeight,w:b.width/el.videoWidth,h:b.height/el.videoHeight}));
   const range=(key:'x'|'y'|'w'|'h')=>Math.max(...centers.map(c=>c[key]))-Math.min(...centers.map(c=>c[key]));
   const last=centers[centers.length-1];
   return range('x')<.055&&range('y')<.055&&range('w')<.07&&range('h')<.07&&last.x>.18&&last.x<.82&&last.y>.16&&last.y<.84;
  };
  const next=async()=>{
   if(cancelled||cancelRef.current||!streamRef.current)return;
   let delay=700;
   try{
    const blob=await frameBlob(.68);
    if(!blob){setScanNote('Waiting for the camera video stream…');delay=250;return}
    const data=new FormData();data.append('file',blob,`scan-${Date.now()}.jpg`);
    const {data:det}=await api.post('/face/detect',data);
    const boxes=(det.boxes||[]) as Box[];const exactlyOne=det.faces_detected===1&&boxes.length===1;
    if(!exactlyOne){history=[];emptyFrames=det.faces_detected===0?emptyFrames+1:0;setStage(mustLeave?'rejected':'searching');setScanNote(det.faces_detected>1?'More than one face detected. Show one face at a time.':'Searching for a face inside the guide.');if(mustLeave&&emptyFrames>=3){mustLeave=false;setStage('searching');setScanNote('Previous face left the detection region. Ready for a new face.')}return}
    emptyFrames=0;const box=boxes[0];
    if(mustLeave){setStage('rejected');setScanNote('Move the previous face out of frame before another attempt.');return}
    history.push(box);history=history.slice(-5);setStage('detected');setScanNote('Face detected. Hold still while the position stabilizes.');
    if(!runningRef.current&&Date.now()>=cooldownUntil&&isStable(history)){
     runningRef.current=true;callbackRef.current.onResult(null);setStage('locked');setScanNote('Face position is stable. Capturing and verifying automatically…');
     await new Promise(resolve=>window.setTimeout(resolve,250));
     const captured=await frameBlob(.92);
     if(!captured||captured.size===0)throw new Error('The camera frame could not be captured.');
     const file=new File([captured],`verisense-live-${Date.now()}.jpg`,{type:'image/jpeg'});
     setStage('verifying');setScanNote('Captured JPEG sent to the active face verifier. Waiting for its decision…');
     const body=new FormData();body.append('user_id',userId);body.append('algorithm','svm');body.append('capture_source','Live Camera');body.append('file',file,file.name);
     try{
      const {data:result}=await api.post('/verify/face',body);
      const enriched={...result,claimed_user_id:userId,claimed_display_name:userName,capture_source:'Live Camera',request_completed:true};
      callbackRef.current.onResult(enriched);history=[];cooldownUntil=Date.now()+1800;
      if(result.accepted){setStage('accepted');setScanNote('Backend accepted the claimed identity. This live session has stopped.');stopTracks();return}
      setStage('rejected');setScanNote('Backend rejected this attempt. Move out of frame; scanning will resume for a new capture.');mustLeave=true;emptyFrames=0;
      await new Promise(resolve=>window.setTimeout(resolve,1600));callbackRef.current.onResult(null);
     }catch(apiError:any){callbackRef.current.onResult({error:apiError.response?.data?.detail||apiError.message||'Verification request failed.',http_status:apiError.response?.status,model_compatibility:apiError.response?.status===409?'incompatible':undefined,claimed_user_id:userId,claimed_display_name:userName,capture_source:'Live Camera',request_completed:!!apiError.response});setStage('error');setScanNote('Verification failed. Stop the camera and reopen it to retry.');cancelled=true}
     finally{runningRef.current=false}
    }
   }catch(e:any){if(e.response?.status===422){history=[];if(!mustLeave){setStage('searching');setScanNote('Camera frame could not be analyzed. Adjust camera framing and lighting.')}}else{setError(e.response?.data?.detail||e.message||'Face scanning failed.');setStage('error');setScanNote('Automatic scanning paused after an error. Stop and reopen the camera to retry.');cancelled=true}}
   finally{if(!cancelled&&!cancelRef.current&&streamRef.current)timer=window.setTimeout(()=>void next(),delay)}
  };
  if(!runningRef.current)timer=window.setTimeout(()=>void next(),350);
  return()=>{cancelled=true;window.clearTimeout(timer);runningRef.current=false};
 },[stream,userId,userName,setStage,stopTracks]);

 const badge=statusText[state];
 return <section className="hud-device face-device live-camera-capture auto-face-camera">
  <div className="device-heading"><span><ScanFace size={16}/> LIVE CAMERA — AUTOMATIC</span><i className={stream?'signal-live':''}>{badge}</i></div>
  <div className={`face-preview auto-scan-preview state-${state}`}>{stream?<video ref={video} playsInline muted autoPlay/>:<div className="face-placeholder"><div className="reticle"><ScanFace size={66}/><svg viewBox="0 0 240 220" aria-hidden="true"><path d="M120 25 C72 25 58 64 61 112 C64 163 87 190 120 194 C153 190 176 163 179 112 C182 64 168 25 120 25Z"/><path d="M70 89 Q94 76 111 88 M129 88 Q148 76 170 89 M105 119 Q120 111 135 119 M98 151 Q120 162 142 151 M120 27 L120 188 M65 111 Q120 128 175 111"/></svg></div><span>CAMERA CLOSED · NO IMAGE SUBMITTED</span></div>}
   {stream&&<><div className="guide-box"/><div className="face-scanline"/><div className="landmark-dots"><b/><b/><b/><b/><b/></div></>}
   <span className="preview-status">{badge}</span>
  </div>
  <div className="device-controls"><div className="auto-camera-actions">{!stream?<button type="button" className="button primary" onClick={()=>void startCamera()}><Camera size={14}/>Open Camera</button>:<button type="button" className="button ghost" onClick={()=>{stopTracks();setStage('idle');setScanNote('Camera stopped. No frame was submitted unless a verification result is shown.')}}><CameraOff size={14}/>Stop Camera</button>}
   {devices.length>1&&<label className="camera-select-label">Switch camera<select aria-label="Switch camera" value={deviceId} onChange={e=>{setDeviceId(e.target.value);if(stream)void startCamera(e.target.value)}}>{devices.map((item,i)=><option key={item.deviceId} value={item.deviceId}>{item.label||`Camera ${i+1}`}</option>)}</select></label>}
  </div><small role="status">{error||scanNote}</small>{state==='error'&&<small className="capture-stage-error">Verification error is not an identity rejection. Reopen the camera to retry.</small>}</div>
 </section>
}

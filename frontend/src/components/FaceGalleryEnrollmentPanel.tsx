import {useEffect,useState} from 'react';
import {ScanFace,Users} from 'lucide-react';
import {User} from '../api';
import FaceGalleryEnrollment from './FaceGalleryEnrollment';

type Props={people:User[];disabled?:boolean;onComplete:(userId:string)=>void};
export default function FaceGalleryEnrollmentPanel({people,disabled,onComplete}:Props){
 const [selectedId,setSelectedId]=useState(''),[completedId,setCompletedId]=useState('');
 useEffect(()=>{setSelectedId(current=>people.some(person=>person.user_id===current)?current:people[0]?.user_id||'')},[people]);
 const person=people.find(item=>item.user_id===selectedId);
 return <section className="panel face-enrollment-list" id="face-enrollment-panel"><div className="panel-head"><div><span className="eyebrow">IMPROVED_V2 · ACTIVE MODEL</span><h3>Face Enrollment — Register Face</h3></div><ScanFace/></div><p className="muted">Select the participant whose face gallery you are registering. Three reference images and a separate consistency image are required. The backend checks the actual active model response.</p>{people.length?<><label className="enrollment-participant-select">Selected participant<select value={selectedId} onChange={e=>setSelectedId(e.target.value)} disabled={disabled}><option value="">Choose a participant</option>{people.map(item=><option key={item.user_id} value={item.user_id}>{item.display_name} · {item.user_id}</option>)}</select></label>{person&&<div className="selected-enrollment-person"><Users size={16}/><span>Registering for <b>{person.display_name}</b><code>{person.user_id}</code></span><small>{person.samples?.face||0} saved face sample(s)</small></div>}{person&&(!person.samples?.face||completedId===person.user_id)&&<FaceGalleryEnrollment key={person.user_id} userId={person.user_id} userName={person.display_name} disabled={disabled} onComplete={()=>{setCompletedId(person.user_id);onComplete(person.user_id)}}/>}{person&&!!person.samples?.face&&completedId!==person.user_id&&<div className="enrollment-existing-notice"><b>Face gallery already exists for this participant.</b><span>The enrollment API protects existing samples and will not overwrite or append another four-image batch. Select a participant with no face samples to register a new gallery.</span></div>}</>:<div className="empty inline">Create a consented participant in Collect Samples first, then select them here.</div>}</section>
}

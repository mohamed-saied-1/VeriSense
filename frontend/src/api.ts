import axios from 'axios';
export const api=axios.create({baseURL:import.meta.env.VITE_API_URL||'http://127.0.0.1:8000/api'});
export type User={user_id:string;display_name:string;enrolled_at?:string;samples?:Record<string,number>;voice_gallery?:{exists?:boolean;enrolled?:boolean;reference_count?:number;mean_template_ready?:boolean;status?:string;model_version?:string}};
export async function uploadSample(modality:string,user_id:string,file:File,session_id?:string){const body=new FormData();body.append('user_id',user_id);body.append('file',file);if(session_id)body.append('session_id',session_id);return (await api.post(`/samples/${modality}`,body)).data}

import axios from "axios";
import type {
  CatalogRow, Classifier, CommandOutcome, Dashboard, DatasetStats, ExperimentResult, FingerprintAnalysis, Job, Modality, Participant, Problem,
  Settings, VerifyResult,
} from "../types";

export const api = axios.create({ baseURL: "" });
api.interceptors.request.use((cfg) => {
  const t = sessionStorage.getItem("vs_admin");
  if (t) cfg.headers["X-Admin-Token"] = t;
  return cfg;
});

/** Turn any failure into one displayable shape. Backend codes: model_not_trained, not_enrolled, quality_check_failed, undecodable_file. */
export function problem(e: unknown): Problem {
  if (axios.isAxiosError(e)) {
    const status = e.response?.status ?? 0;
    if (!e.response) return { code: "network", message: "Cannot reach the VeriSense backend. Start it on port 8000 and try again.", reasons: [], status };
    const d = e.response.data?.detail;
    if (typeof d === "string") return { code: status === 403 ? "forbidden" : "error", message: d, reasons: [], status };
    if (Array.isArray(d)) return { code: "invalid", message: d.map((x) => x.msg).join("; "), reasons: [], status };
    if (d && typeof d === "object") return { code: d.code ?? "error", message: d.message ?? "Request failed.", reasons: d.reasons ?? [], status };
    return { code: "error", message: `Request failed (${status}).`, reasons: [], status };
  }
  return { code: "error", message: e instanceof Error ? e.message : "Unexpected error.", reasons: [], status: 0 };
}

const form = (fields: Record<string, string | Blob | undefined | null>) => {
  const f = new FormData();
  Object.entries(fields).forEach(([k, v]) => {
    if (v === undefined || v === null) return;
    if (v instanceof Blob) f.append(k, v, `${k}.${v.type.includes("wav") ? "wav" : "png"}`);
    else f.append(k, v);
  });
  return f;
};

// participants & enrollment
export const listParticipants = () => api.get<Participant[]>("/api/participants").then((r) => r.data);
export const createParticipant = (display_name: string, consent: boolean) => api.post<Participant>("/api/participants", { display_name, consent }).then((r) => r.data);
export const deleteParticipant = (id: string) => api.delete(`/api/participants/${id}`);
export const updatePolicy = (id: string, body: { permissions?: string[]; fingerprint_required?: boolean }) => api.put<Participant>(`/api/participants/${id}/policy`, body).then((r) => r.data);
export const newSession = (id: string) => api.post<{ session_id: number; label: string }>(`/api/participants/${id}/sessions`).then((r) => r.data);
export const uploadSample = (id: string, modality: Modality, blob: Blob, sessionId?: number) =>
  api.post<{ sample_id: string; session_label: string; quality: Record<string, number>; face_box: number[] | null }>(`/api/participants/${id}/samples/${modality}`, form({ file: blob, session_id: sessionId ? String(sessionId) : undefined })).then((r) => r.data);
export const listSamples = (id: string) => api.get<{ sample_id: string; modality: Modality; session_label: string; created_at: string }[]>(`/api/participants/${id}/samples`).then((r) => r.data);
export const deleteSample = (sampleId: string) => api.delete(`/api/samples/${sampleId}`);
export const enrollmentStatus = (id: string) => api.get(`/api/participants/${id}/enrollment`).then((r) => r.data);

// dashboard / dataset / settings
export const getDashboard = () => api.get<Dashboard>("/api/dashboard").then((r) => r.data);
export const getDatasetStats = () => api.get<DatasetStats>("/api/dataset/stats").then((r) => r.data);
export const exportDataset = () => api.post<{ exported_samples: number; layout: string }>("/api/dataset/export").then((r) => r.data);
export const getSettings = () => api.get<Settings>("/api/settings").then((r) => r.data);
export const putSettings = (body: Partial<Pick<Settings, "retain_raw_samples" | "command_auth_policy" | "session_ttl_seconds" | "threshold_overrides">>) => api.put<Settings>("/api/settings", body).then((r) => r.data);

// training & evaluation
export const startTraining = (classifiers: Classifier[], targets: string[]) => api.post<Job>("/api/training/run", { classifiers, targets }).then((r) => r.data);
export const getJob = (id: string) => api.get<Job>(`/api/training/jobs/${id}`).then((r) => r.data);
export const getModels = () => api.get<{ key: string; classifier: string | null; modality: string | null; features: string | null; threshold: number | null; params: Record<string, string> | null; evaluated_at: number | null }[]>("/api/models").then((r) => r.data);
export const getRuns = () => api.get<{ run_id: string; created: number; classifiers: string[]; targets: string[]; n_results: number; n_evaluated: number; n_not_evaluated: number; n_failed: number }[]>("/api/evaluation/runs").then((r) => r.data);
export const getCatalog = () => api.get<CatalogRow[]>("/api/evaluation/catalog").then((r) => r.data);
export const getResults = (params?: { modality?: string; classifier?: string; full?: boolean }) => api.get<ExperimentResult[]>("/api/evaluation/results", { params }).then((r) => r.data);
export const getResult = (key: string) => api.get<ExperimentResult>(`/api/evaluation/results/${key}`).then((r) => r.data);
export const downloadResults = async (format: "csv" | "json") => {
  const r = await api.get("/api/evaluation/export", { params: { format }, responseType: "blob" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(r.data); a.download = `verisense_results.${format}`; a.click(); URL.revokeObjectURL(a.href);
};

// verification
export const verifySingle = (modality: Modality, claimed: string, classifier: Classifier, blob: Blob) =>
  api.post<VerifyResult>(`/api/verify/${modality}`, form({ claimed_user_id: claimed, classifier, file: blob })).then((r) => r.data);
export const verifyFusion = (claimed: string, classifier: Classifier, face: Blob, voice: Blob) =>
  api.post<VerifyResult>("/api/verify/fusion", form({ claimed_user_id: claimed, classifier, face, voice })).then((r) => r.data);
export const verifyHierarchical = (claimed: string, classifier: Classifier, inputs: { face?: Blob | null; voice?: Blob | null; fingerprint?: Blob | null }) =>
  api.post<VerifyResult>("/api/verify/hierarchical", form({ claimed_user_id: claimed, classifier, ...inputs })).then((r) => r.data);

// analysis (stateless)
export const analyzeFace = (blob: Blob) => api.post<{ face_found: boolean; face_box: number[] | null; image_size: number[]; quality: Record<string, unknown> }>("/api/analyze/face", form({ file: blob })).then((r) => r.data);
export const analyzeFingerprint = (blob: Blob) => api.post<FingerprintAnalysis>("/api/analyze/fingerprint", form({ file: blob })).then((r) => r.data);
export const analyzeVoice = (blob: Blob) => api.post<{ quality: Record<string, unknown>; features: { dimension: number; mfcc_mean: number[]; mfcc_std: number[]; zcr_mean_std: number[]; rms_mean_std: number[] } | null }>("/api/analyze/voice", form({ file: blob })).then((r) => r.data);

// speech commands
export const commandStatus = () => api.get<{ samples_per_command: Record<string, number>; trained: boolean; model: { vocabulary: string[]; cv_accuracy: number; cv_note: string } | null }>("/api/commands/status").then((r) => r.data);
export const addCommandSample = (label: string, blob: Blob) => api.post("/api/commands/samples", form({ label, file: blob })).then((r) => r.data);
export const trainCommands = () => api.post<{ vocabulary: string[]; cv_accuracy: number; cv_note: string }>("/api/commands/train").then((r) => r.data);
export const executeCommand = (blob: Blob, token: string) => api.post<CommandOutcome>("/api/commands/execute", form({ file: blob }), { headers: { "X-Session-Token": token } }).then((r) => r.data);

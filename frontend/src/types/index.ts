export type Modality = "face" | "voice" | "fingerprint";
export type Classifier = "svm" | "rf" | "knn";
export type StageStatus = "pending" | "processing" | "passed" | "failed" | "skipped";

export interface Participant {
  id: string; display_name: string; created_at: string; consent_at: string; permissions: string[];
  fingerprint_required: boolean; sample_counts: Record<Modality, number>; sessions: number;
}
export interface Stage {
  stage: string; status: StageStatus; score: number | null; threshold: number | null; model_key: string | null; classifier: string | null;
  quality: Record<string, unknown> | null; reasons: string[]; explanation: string; processing_ms: number;
}
export interface SessionGrant { token: string; expires_at: string; method: string; ttl_seconds: number }
export interface VerifyResult {
  claimed_user_id: string; mode: string; accepted: boolean; verdict: "accepted" | "rejected"; model_used: string | null; score: number | null;
  threshold: number | null; quality: Record<string, unknown> | null; processing_ms: number; explanation: string; policy: string | null;
  stages: Stage[]; session: SessionGrant | null;
}
export interface Job { id: string; kind: string; status: "queued" | "running" | "completed" | "failed"; progress: number; message: string; run_id: string | null; error: string | null }
export interface Confusion { tp: number; fn: number; fp: number; tn: number }
export interface Metrics {
  threshold: number; confusion_matrix: Confusion; n_genuine: number; n_impostor: number; accuracy: number; balanced_accuracy: number;
  precision: number | null; recall: number | null; f1: number; far: number | null; frr: number | null;
  far_ci95: [number, number] | null; frr_ci95: [number, number] | null; eer?: number; eer_informational?: number; auc: number;
  roc?: { fpr: number[]; tpr: number[]; thresholds: number[]; auc: number };
  rejected_at_stage?: Record<string, { genuine_rejected: number; impostor_rejected: number }>;
}
export interface ExperimentResult {
  key: string; status: "evaluated" | "not_evaluated" | "failed"; name: string; modality: string; features?: string; classifier: string;
  reason?: string; params?: Record<string, string>; table?: string; policy?: string; threshold?: number; threshold_source?: string;
  dataset?: { n_rows: number; n_users: number; users: string[]; rows_per_partition: Record<string, number>; dropped_users: string[]; refs_per_user: number };
  training_pairs?: { n_genuine: number; n_impostor: number; genuine_cross_session_fraction: number };
  validation_trials?: { n_trials: number; n_genuine: number; n_impostor: number };
  test_trials?: { n_trials: number; n_genuine: number; n_impostor: number };
  validation?: Metrics; test?: Metrics; warnings?: string[]; duration_s?: number; evaluated_at?: number; run_id?: string;
  stages?: { stage: number; name: string; threshold: number }[];
}
export interface CatalogRow {
  key: string; name: string; modality: string; classifier: string; status: string; label: string; reason: string | null;
  accuracy?: number; precision?: number; recall?: number; f1?: number; far?: number; frr?: number; auc?: number; eer?: number;
}
export interface Dashboard {
  participants: number; samples: number; modality_distribution: Record<Modality, number>; verification_attempts: number; successful: number; failed: number;
  models: { trained: number; evaluated_experiments: number };
  latest_experiments: { key: string; name: string; classifier: string; far: number; frr: number; eer: number; auc: number }[];
  recent_activity: { id: number; mode: string; claimed_user: string; verdict: boolean; created_at: string; processing_ms: number }[];
}
export interface DatasetStats {
  participants: number; totals: Record<Modality, number>; capture_sessions: number; suggested_targets: Record<Modality, number>; suggested_sessions: number;
  participants_missing_a_modality: number; quality: Record<string, { metric: string; mean: number | null; n: number }>;
  per_participant: { participant_id: string; display_name: string; counts: Record<Modality, number>; sessions: number; missing_modalities: Modality[]; completeness: number; ready_for_evaluation: boolean }[];
}
export interface Settings {
  retain_raw_samples: boolean; command_auth_policy: "hierarchical" | "fusion" | "either"; session_ttl_seconds: number;
  threshold_overrides: Record<string, number>; max_upload_mb: number; local_processing_only: boolean; limitations: string[];
}
export interface CommandOutcome {
  outcome: "executed" | "denied" | "unknown_command" | "rejected_audio"; executed: boolean; recognized: string | null; confidence: number; permitted: boolean | null;
  result: Record<string, unknown> | null; reason: string; user: { id: string; display_name: string }; session_expires_at: string; scores?: Record<string, number>;
}
export interface FingerprintAnalysis {
  quality: { ok: boolean; foreground_ratio: number; mean_coherence: number; n_minutiae: number; reasons: string[] };
  ridge_period_px: number; images: Record<"original" | "enhanced" | "gabor" | "binary" | "minutiae", string>;
  minutiae: { x: number; y: number; type: string }[]; n_endings: number; n_bifurcations: number;
}
export interface Problem { code: string; message: string; reasons: string[]; status: number }

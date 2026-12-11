from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ParticipantCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=80, description="Real or pseudonymous participant name")
    consent: bool = Field(description="Explicit informed consent to biometric data collection")


class PolicyUpdate(BaseModel):
    permissions: list[str] | None = None
    fingerprint_required: bool | None = None


class ParticipantOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    display_name: str
    created_at: datetime
    consent_at: datetime
    permissions: list[str]
    fingerprint_required: bool
    sample_counts: dict[str, int] = {}
    sessions: int = 0


class TrainRequest(BaseModel):
    classifiers: list[Literal["svm", "rf", "knn"]] = ["svm", "rf"]
    targets: list[Literal["face", "voice", "fusion", "fingerprint"]] = ["face", "voice", "fusion", "fingerprint"]
    seed: int = 42


class JobOut(BaseModel):
    id: str
    kind: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: float
    message: str
    run_id: str | None = None
    error: str | None = None


class StageOut(BaseModel):
    stage: str
    status: Literal["pending", "processing", "passed", "failed", "skipped"]
    score: float | None = None
    threshold: float | None = None
    model_key: str | None = None
    classifier: str | None = None
    quality: dict[str, Any] | None = None
    reasons: list[str] = []
    explanation: str = ""
    processing_ms: float = 0.0


class SessionOut(BaseModel):
    token: str
    expires_at: datetime
    method: str
    ttl_seconds: int


class VerifyOut(BaseModel):
    claimed_user_id: str
    mode: str
    accepted: bool
    verdict: Literal["accepted", "rejected"]
    model_used: str | None = None
    score: float | None = None
    threshold: float | None = None
    quality: dict[str, Any] | None = None
    processing_ms: float
    explanation: str
    policy: str | None = None
    stages: list[StageOut]
    session: SessionOut | None = None


class SettingsUpdate(BaseModel):
    retain_raw_samples: bool | None = None
    command_auth_policy: Literal["hierarchical", "fusion", "either"] | None = None
    session_ttl_seconds: int | None = Field(default=None, ge=30, le=3600)
    threshold_overrides: dict[str, float] | None = None

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..database.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Participant(Base):
    __tablename__ = "participants"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    display_name: Mapped[str] = mapped_column(String(80))
    consent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    permissions: Mapped[list] = mapped_column(JSON, default=lambda: ["DASHBOARD", "HELP", "LOCK"])
    fingerprint_required: Mapped[bool] = mapped_column(Boolean, default=False)
    sessions = relationship("CaptureSession", cascade="all, delete-orphan", back_populates="participant")
    samples = relationship("Sample", cascade="all, delete-orphan", back_populates="participant")


class CaptureSession(Base):
    __tablename__ = "capture_sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id", ondelete="CASCADE"))
    index: Mapped[int] = mapped_column(Integer)                      # 1, 2, 3 ... per participant
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    participant = relationship("Participant", back_populates="sessions")

    @property
    def label(self) -> str:                                          # zero-padded so labels sort chronologically
        return f"s{self.index:03d}"


class Sample(Base):
    __tablename__ = "samples"
    __table_args__ = (UniqueConstraint("participant_id", "modality", "content_hash"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    participant_id: Mapped[str] = mapped_column(ForeignKey("participants.id", ondelete="CASCADE"))
    session_id: Mapped[int] = mapped_column(ForeignKey("capture_sessions.id", ondelete="CASCADE"))
    modality: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    quality: Mapped[dict] = mapped_column(JSON, default=dict)
    content_hash: Mapped[str] = mapped_column(String(64))
    feature_file: Mapped[str] = mapped_column(String(200))           # relative, private, never returned by the API
    raw_file: Mapped[str | None] = mapped_column(String(200), nullable=True)
    participant = relationship("Participant", back_populates="samples")
    session = relationship("CaptureSession")


class VerificationAttempt(Base):
    """Audit log. Holds decisions and scores only - never raw biometric data."""
    __tablename__ = "verification_attempts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    mode: Mapped[str] = mapped_column(String(40))
    claimed_user: Mapped[str] = mapped_column(String(32))
    verdict: Mapped[bool] = mapped_column(Boolean)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    processing_ms: Mapped[float] = mapped_column(Float, default=0.0)


class VerificationSession(Base):
    __tablename__ = "verification_sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    participant_id: Mapped[str] = mapped_column(String(32))
    method: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)


class CommandSample(Base):
    __tablename__ = "command_samples"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    label: Mapped[str] = mapped_column(String(32))
    participant_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    feature_file: Mapped[str] = mapped_column(String(200))
    content_hash: Mapped[str] = mapped_column(String(64))


class AppSetting(Base):
    __tablename__ = "app_settings"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)

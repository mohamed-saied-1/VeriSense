"""Admin role check (env-configured token), verification-session tokens (stored hashed, short-lived)."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import timedelta

from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..database import get_db
from ..models import VerificationSession, utcnow


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    expected = os.environ.get("VERISENSE_ADMIN_TOKEN", "")
    if not expected:
        raise HTTPException(403, "Admin actions are disabled: set VERISENSE_ADMIN_TOKEN in the backend environment.")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(403, "Administrator token required.")


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_session(db: Session, participant_id: str, method: str, ttl_seconds: int | None = None) -> tuple[str, VerificationSession]:
    token = secrets.token_urlsafe(32)
    ttl = ttl_seconds or get_settings().session_ttl_seconds
    row = VerificationSession(token_hash=hash_token(token), participant_id=participant_id, method=method,
                              expires_at=utcnow() + timedelta(seconds=ttl))
    db.add(row); db.commit()
    return token, row


def resolve_session(db: Session, token: str | None) -> VerificationSession:
    if not token:
        raise HTTPException(401, "No verification session. Verify your identity first.")
    row = db.query(VerificationSession).filter_by(token_hash=hash_token(token)).first()
    if row is None or row.revoked:
        raise HTTPException(401, "Invalid or revoked verification session.")
    exp = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=utcnow().tzinfo)
    if exp <= utcnow():
        raise HTTPException(401, "Verification session expired. Verify your identity again.")
    return row

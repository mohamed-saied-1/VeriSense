"""Short-lived opaque voice sessions stored as hashes in the active SQLite DB."""
from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException

IDLE_TTL_SECONDS = 300
ABSOLUTE_TTL_SECONDS = 600
MAX_ACTIONS = 20
SPEAKER_AUTH_TTL_SECONDS = 300
SESSION_EXPIRED_DETAIL = "Voice session expired. Verify this participant's face again to restart voice access."
SPEAKER_AUTH_REQUIRED_DETAIL = "Speaker verification is required or has expired. Submit a fresh speaker verification sample before recording a command."


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def issue_session(db, user_id: str, method: str = "face_verification") -> tuple[str, str]:
    token = secrets.token_urlsafe(36)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=ABSOLUTE_TTL_SECONDS)
    db.execute(
        "INSERT INTO voice_sessions(token_hash,user_id,method,created_at,expires_at,last_seen_at,action_count,revoked) "
        "VALUES(?,?,?,?,?,?,0,0)",
        (hash_token(token), user_id, method, now.isoformat(), expires.isoformat(), now.isoformat()),
    )
    return token, expires.isoformat()


def require_session(db, token: str | None, *, touch: bool = True):
    if not token:
        raise HTTPException(401, "Authenticate with an accepted face verification before using voice enrollment or commands.")
    row = db.execute("SELECT * FROM voice_sessions WHERE token_hash=?", (hash_token(token),)).fetchone()
    if row is None or row["revoked"]:
        raise HTTPException(401, "Voice session is invalid or revoked.")
    now = datetime.now(timezone.utc)
    expires = datetime.fromisoformat(row["expires_at"])
    last_seen = datetime.fromisoformat(row["last_seen_at"])
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if last_seen.tzinfo is None:
        last_seen = last_seen.replace(tzinfo=timezone.utc)
    if expires <= now or (now - last_seen).total_seconds() > IDLE_TTL_SECONDS:
        db.execute("UPDATE voice_sessions SET revoked=1 WHERE token_hash=?", (hash_token(token),))
        raise HTTPException(401, SESSION_EXPIRED_DETAIL)
    if row["action_count"] >= MAX_ACTIONS:
        raise HTTPException(401, "Voice session action limit reached. Verify the participant again.")
    participant = db.execute("SELECT user_id FROM participants WHERE user_id=? AND consent=1", (row["user_id"],)).fetchone()
    if participant is None:
        raise HTTPException(401, "The consented session owner no longer exists.")
    if touch:
        db.execute("UPDATE voice_sessions SET last_seen_at=? WHERE token_hash=?", (now.isoformat(), hash_token(token)))
        row = db.execute("SELECT * FROM voice_sessions WHERE token_hash=?", (hash_token(token),)).fetchone()
    return row


def refresh_session_activity(db, token: str | None):
    """Refresh an already-authenticated request at successful completion.

    Idle time is checked by ``require_session`` at request entry. This helper
    does not let a long-running request bypass the fixed absolute expiry, a
    revocation, or a consent withdrawal.
    """
    if not token:
        raise HTTPException(401, SESSION_EXPIRED_DETAIL)
    token_hash = hash_token(token)
    row = db.execute("SELECT * FROM voice_sessions WHERE token_hash=?", (token_hash,)).fetchone()
    if row is None or row["revoked"]:
        raise HTTPException(401, "Voice session is invalid or revoked. Verify the participant's face again.")
    now = datetime.now(timezone.utc)
    expires = datetime.fromisoformat(row["expires_at"])
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires <= now:
        db.execute("UPDATE voice_sessions SET revoked=1 WHERE token_hash=?", (token_hash,))
        raise HTTPException(401, SESSION_EXPIRED_DETAIL)
    participant = db.execute(
        "SELECT user_id FROM participants WHERE user_id=? AND consent=1", (row["user_id"],)
    ).fetchone()
    if participant is None:
        raise HTTPException(401, "The consented session owner no longer exists. Verify the participant's face again.")
    db.execute("UPDATE voice_sessions SET last_seen_at=? WHERE token_hash=?", (now.isoformat(), token_hash))
    return db.execute("SELECT * FROM voice_sessions WHERE token_hash=?", (token_hash,)).fetchone()


def revoke_session(db, token: str) -> None:
    token_hash = hash_token(token)
    db.execute("UPDATE voice_sessions SET revoked=1 WHERE token_hash=?", (token_hash,))
    db.execute("DELETE FROM speaker_authorizations WHERE token_hash=?", (token_hash,))


def set_speaker_authorization(db, token: str, user_id: str, model_version: str) -> str:
    """Record a successful ECAPA decision for this existing server session."""
    from datetime import timedelta

    token_hash = hash_token(token)
    verified = datetime.now(timezone.utc)
    expires = verified + timedelta(seconds=SPEAKER_AUTH_TTL_SECONDS)
    db.execute(
        "INSERT INTO speaker_authorizations(token_hash,user_id,verified_at,expires_at,model_version) VALUES(?,?,?,?,?) "
        "ON CONFLICT(token_hash) DO UPDATE SET user_id=excluded.user_id,verified_at=excluded.verified_at,"
        "expires_at=excluded.expires_at,model_version=excluded.model_version",
        (token_hash, user_id, verified.isoformat(), expires.isoformat(), model_version),
    )
    return expires.isoformat()


def clear_speaker_authorization(db, token: str | None) -> None:
    if token:
        db.execute("DELETE FROM speaker_authorizations WHERE token_hash=?", (hash_token(token),))


def require_speaker_authorization(db, token: str | None, user_id: str):
    if not token:
        raise HTTPException(401, SPEAKER_AUTH_REQUIRED_DETAIL)
    row = db.execute("SELECT * FROM speaker_authorizations WHERE token_hash=? AND user_id=?",
                     (hash_token(token), user_id)).fetchone()
    if row is None:
        raise HTTPException(401, SPEAKER_AUTH_REQUIRED_DETAIL)
    expires = datetime.fromisoformat(row["expires_at"])
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires <= datetime.now(timezone.utc):
        db.execute("DELETE FROM speaker_authorizations WHERE token_hash=?", (hash_token(token),))
        raise HTTPException(401, SPEAKER_AUTH_REQUIRED_DETAIL)
    return row

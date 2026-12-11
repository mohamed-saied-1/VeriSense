"""SQLite storage used by the current FastAPI application.

This module has a unique import name because ``app/database/`` is also present
for an unrelated SQLAlchemy scaffold. Keeping those imports distinct prevents
Python's package resolution from selecting the wrong database implementation.
"""
import sqlite3
import os
from contextlib import contextmanager
from pathlib import Path

from .config import DB_PATH as DEFAULT_DB_PATH

DB_PATH = DEFAULT_DB_PATH
TEST_DB_ROOT: Path | None = None


def _resolved_db_path() -> Path:
    path = Path(DB_PATH).resolve()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        root = Path(TEST_DB_ROOT).resolve() if TEST_DB_ROOT is not None else None
        if root is None or not path.is_relative_to(root):
            raise RuntimeError(
                "Refusing SQLite access during pytest outside the test's temporary database directory."
            )
    return path


@contextmanager
def connect():
    path = _resolved_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db():
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS participants (
          user_id TEXT PRIMARY KEY, display_name TEXT NOT NULL,
          consent INTEGER NOT NULL CHECK(consent IN (0,1)), enrolled_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS samples (
          sample_id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES participants(user_id) ON DELETE CASCADE,
          modality TEXT NOT NULL CHECK(modality IN ('face','voice','fingerprint')),
          session_id TEXT NOT NULL, captured_at TEXT NOT NULL, path TEXT NOT NULL,
          quality TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS attempts (
          attempt_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, modality TEXT NOT NULL,
          model TEXT NOT NULL, accepted INTEGER NOT NULL, score REAL NOT NULL,
          threshold REAL NOT NULL, created_at TEXT NOT NULL, explanation TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS voice_sessions (
          token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES participants(user_id) ON DELETE CASCADE,
          method TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
          last_seen_at TEXT NOT NULL, action_count INTEGER NOT NULL DEFAULT 0,
          revoked INTEGER NOT NULL DEFAULT 0 CHECK(revoked IN (0,1))
        );
        CREATE TABLE IF NOT EXISTS speaker_authorizations (
          token_hash TEXT PRIMARY KEY REFERENCES voice_sessions(token_hash) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES participants(user_id) ON DELETE CASCADE,
          verified_at TEXT NOT NULL, expires_at TEXT NOT NULL, model_version TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS voice_galleries (
          user_id TEXT PRIMARY KEY REFERENCES participants(user_id) ON DELETE CASCADE,
          path TEXT NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL,
          sample_hashes TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS deepprint_fingerprint_galleries (
          user_id TEXT PRIMARY KEY REFERENCES participants(user_id) ON DELETE CASCADE,
          private_path TEXT NOT NULL, model_id TEXT NOT NULL, model_sha256 TEXT NOT NULL,
          preprocessing_version TEXT NOT NULL, aggregation_strategy TEXT NOT NULL,
          reference_count INTEGER NOT NULL CHECK(reference_count = 4),
          threshold REAL NOT NULL,
          enrolled_at TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('ready','legacy','unavailable'))
        );
        CREATE TABLE IF NOT EXISTS voice_command_permissions (
          user_id TEXT NOT NULL REFERENCES participants(user_id) ON DELETE CASCADE,
          command_id TEXT NOT NULL, granted INTEGER NOT NULL CHECK(granted IN (0,1)),
          PRIMARY KEY(user_id, command_id)
        );
        CREATE TABLE IF NOT EXISTS pending_voice_actions (
          action_id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES participants(user_id) ON DELETE CASCADE,
          token_hash TEXT NOT NULL, command_id TEXT NOT NULL, created_at TEXT NOT NULL,
          expires_at TEXT NOT NULL, consumed INTEGER NOT NULL DEFAULT 0 CHECK(consumed IN (0,1))
        );
        """)
        _migrate_deepprint_threshold_range(db)


def _migrate_deepprint_threshold_range(db: sqlite3.Connection) -> None:
    """Remove a legacy probability-range CHECK from SVM decision thresholds.

    DeepPrint's SVC decision_function is a margin, not a probability; its
    validation-selected threshold can be negative. Rebuild only the additive
    DeepPrint gallery table, copying every row in one SQLite transaction.
    """
    row = db.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='deepprint_fingerprint_galleries'"
    ).fetchone()
    if row is None or not row["sql"]:
        return
    normalized = "".join(str(row["sql"]).lower().split())
    if "check(threshold>=0andthreshold<=1)" not in normalized:
        return

    db.execute("BEGIN IMMEDIATE")
    db.execute("DROP TABLE IF EXISTS deepprint_fingerprint_galleries__migration")
    db.execute("""CREATE TABLE deepprint_fingerprint_galleries__migration (
      user_id TEXT PRIMARY KEY REFERENCES participants(user_id) ON DELETE CASCADE,
      private_path TEXT NOT NULL, model_id TEXT NOT NULL, model_sha256 TEXT NOT NULL,
      preprocessing_version TEXT NOT NULL, aggregation_strategy TEXT NOT NULL,
      reference_count INTEGER NOT NULL CHECK(reference_count = 4),
      threshold REAL NOT NULL, enrolled_at TEXT NOT NULL,
      status TEXT NOT NULL CHECK(status IN ('ready','legacy','unavailable'))
    )""")
    db.execute("""INSERT INTO deepprint_fingerprint_galleries__migration
      (user_id,private_path,model_id,model_sha256,preprocessing_version,
       aggregation_strategy,reference_count,threshold,enrolled_at,status)
      SELECT user_id,private_path,model_id,model_sha256,preprocessing_version,
       aggregation_strategy,reference_count,threshold,enrolled_at,status
      FROM deepprint_fingerprint_galleries""")
    db.execute("DROP TABLE deepprint_fingerprint_galleries")
    db.execute("""ALTER TABLE deepprint_fingerprint_galleries__migration
      RENAME TO deepprint_fingerprint_galleries""")

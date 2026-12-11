import sqlite3
from contextlib import contextmanager
from .config import DB_PATH

@contextmanager
def connect():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        yield db
        db.commit()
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
        """)

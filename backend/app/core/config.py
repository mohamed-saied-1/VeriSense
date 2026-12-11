"""Environment-based configuration (no hard-coded secrets)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).resolve()


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path
    datasets_dir: Path
    database_url: str
    random_seed: int
    max_upload_mb: int
    session_ttl_seconds: int
    cors_origins: tuple[str, ...]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    datasets = _env_path("VERISENSE_DATASETS_DIR", BACKEND_DIR / "datasets")
    return Settings(
        artifacts_dir=_env_path("VERISENSE_ARTIFACTS_DIR", BACKEND_DIR / "artifacts"),
        datasets_dir=datasets,
        database_url=os.environ.get("VERISENSE_DATABASE_URL", f"sqlite:///{datasets / 'verisense.db'}"),
        random_seed=int(os.environ.get("VERISENSE_SEED", "42")),
        max_upload_mb=int(os.environ.get("VERISENSE_MAX_UPLOAD_MB", "15")),
        session_ttl_seconds=int(os.environ.get("VERISENSE_SESSION_TTL", "300")),
        cors_origins=tuple(
            o.strip() for o in os.environ.get("VERISENSE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()
        ),
    )

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("VERISENSE_DATA_DIR", ROOT / "data")).resolve()
SAMPLE_DIR = DATA_DIR / "samples"
MODEL_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "verisense.sqlite3"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
ALLOWED_ORIGINS = os.getenv("VERISENSE_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")

for directory in (SAMPLE_DIR, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)

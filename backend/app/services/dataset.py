"""Upload -> quality -> features -> private feature-template storage; table loaders for experiments."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..models import AppSetting, Sample
from .face import ImageDecodeError, decode_image, extract_hog, extract_lbp, preprocess_face
from .fingerprint import (FingerprintDecodeError, assess_quality, decode_fingerprint, extract_fingerprint_features, extract_minutiae,
                          preprocess_fingerprint)
from .fusion import align_modalities
from .verification import select_references
from .voice import AudioDecodeError, extract_voice_features, load_audio, preprocess_audio

MODALITIES = ("face", "voice", "fingerprint")
SUGGESTED_TARGETS = {"face": 25, "voice": 15, "fingerprint": 6}      # suggestions shown in the UI, never enforced
SUGGESTED_SESSIONS = 3


class UploadError(ValueError):
    pass


@dataclass
class Processed:
    ok: bool
    quality: dict
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    boxes: tuple | None = None


def process_upload(modality: str, data: bytes) -> Processed:
    try:
        if modality == "face":
            r = preprocess_face(decode_image(data))
            if r.face is None or not r.quality.ok:
                return Processed(False, r.quality.to_dict(), boxes=r.box)
            return Processed(True, r.quality.to_dict(), {"hog": extract_hog(r.face), "lbp": extract_lbp(r.face)}, r.box)
        if modality == "voice":
            y, sr = load_audio(data)
            y2, q = preprocess_audio(y, sr)
            if y2 is None:
                return Processed(False, q.to_dict())
            return Processed(True, q.to_dict(), {"voice": extract_voice_features(y2)})
        if modality == "fingerprint":
            st = preprocess_fingerprint(decode_fingerprint(data))
            m = extract_minutiae(st)
            q = assess_quality(st, m)
            if not q.ok:
                return Processed(False, q.to_dict())
            return Processed(True, q.to_dict(), {"fp": extract_fingerprint_features(st, m), "minutiae": m})
    except (ImageDecodeError, AudioDecodeError, FingerprintDecodeError) as exc:
        raise UploadError(str(exc)) from exc
    raise UploadError(f"unknown modality '{modality}'")


def content_hash(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()


def private_root() -> Path:
    p = get_settings().datasets_dir / "private"
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_features(rel_dir: str, name: str, arrays: dict[str, np.ndarray]) -> str:
    d = private_root() / rel_dir
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", **arrays)
    return f"{rel_dir}/{name}.npz"


def load_features(rel: str) -> dict[str, np.ndarray]:
    root = private_root().resolve()
    path = (root / rel).resolve()
    if root not in path.parents:                       # path-traversal guard
        raise UploadError("invalid stored path")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def delete_sample_files(sample: Sample) -> None:
    for rel in (sample.feature_file, sample.raw_file):
        if rel:
            try:
                (private_root() / rel).unlink(missing_ok=True)
            except OSError:
                pass


def get_setting(db: Session, key: str, default):
    row = db.get(AppSetting, key)
    return row.value["v"] if row else default


def set_setting(db: Session, key: str, value) -> None:
    row = db.get(AppSetting, key)
    if row:
        row.value = {"v": value}
    else:
        db.add(AppSetting(key=key, value={"v": value}))
    db.commit()


BLOCKS = {"face": ("hog", "lbp"), "voice": ("voice",), "fingerprint": ("fp",)}


def load_tables(db: Session, participant_id: str | None = None) -> dict[str, dict]:
    """Per modality: users, sessions (labels), sample ids, feature blocks, minutiae aux (fingerprint)."""
    out: dict[str, dict] = {}
    for mod in MODALITIES:
        q = db.query(Sample).filter_by(modality=mod)
        if participant_id:
            q = q.filter_by(participant_id=participant_id)
        rows = q.order_by(Sample.participant_id, Sample.session_id, Sample.created_at).all()
        if not rows:
            continue
        feats = [load_features(r.feature_file) for r in rows]
        out[mod] = {
            "users": np.array([r.participant_id for r in rows]),
            "sessions": np.array([r.session.label for r in rows]),
            "ids": np.array([r.id for r in rows]),
            "blocks": {b: np.stack([f[b] for f in feats]) for b in BLOCKS[mod]},
            "aux": [f["minutiae"] for f in feats] if mod == "fingerprint" else None,
        }
    return out


def reference_set(tables: dict, mod: str, participant_id: str, k: int = 5, seed: int = 42):
    """Up to k enrolment references for one participant, round-robin across sessions (same rule as the experiments)."""
    t = tables.get(mod)
    if t is None or not (t["users"] == participant_id).any():
        return None
    idx = np.nonzero(t["users"] == participant_id)[0]
    chosen = select_references(t["users"], t["sessions"], idx, k, np.random.default_rng(seed))[participant_id]
    blocks = {b: v[chosen] for b, v in t["blocks"].items()}
    aux = [t["aux"][i] for i in chosen] if t["aux"] is not None else None
    return blocks, aux


def paired_reference_set(tables: dict, participant_id: str, mods=("face", "voice"), k: int = 5, seed: int = 42):
    """Reference rows where every modality exists for the same capture session (for fusion / multimodal verification)."""
    if any(m not in tables for m in mods):
        return None
    sub = {}
    for m in mods:
        sel = tables[m]["users"] == participant_id
        sub[m] = {"users": tables[m]["users"][sel], "sessions": tables[m]["sessions"][sel], "_idx": np.nonzero(sel)[0]}
    if any(len(v["users"]) == 0 for v in sub.values()):
        return None
    al = align_modalities({m: {"users": v["users"], "sessions": v["sessions"]} for m, v in sub.items()})
    if len(al.users) == 0:
        return None
    rows = select_references(al.users, al.sessions, np.arange(len(al.users)), k, np.random.default_rng(seed))[participant_id]
    blocks, aux = {}, None
    for m in mods:
        gi = sub[m]["_idx"][al.index[m][rows]]
        for b, v in tables[m]["blocks"].items():
            blocks[b] = v[gi]
        if tables[m]["aux"] is not None:
            aux = [tables[m]["aux"][i] for i in gi]
    return blocks, aux

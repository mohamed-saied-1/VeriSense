"""Traditional face preprocessing: grayscale -> Haar detection -> crop -> resize -> normalise -> quality."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FACE_SIZE = 128
ASSET_DIR = Path(__file__).parent / "assets"
CASCADE_NAME = "haarcascade_frontalface_default.xml"

MIN_FACE_PX = 60
MIN_SHARPNESS = 15.0       # variance of Laplacian on the 128x128 crop
BRIGHTNESS_RANGE = (40.0, 220.0)
MIN_CONTRAST = 20.0


class ImageDecodeError(ValueError):
    pass


@dataclass
class FaceQuality:
    ok: bool
    face_found: bool
    n_faces: int = 0
    sharpness: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    face_width_px: int = 0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class FacePreprocessResult:
    face: np.ndarray | None          # uint8 grayscale FACE_SIZE x FACE_SIZE, equalised
    box: tuple[int, int, int, int] | None  # x, y, w, h in original image coordinates
    quality: FaceQuality


@lru_cache(maxsize=1)
def _cascade() -> cv2.CascadeClassifier:
    candidates = []
    if hasattr(cv2, "data"):
        candidates.append(Path(cv2.data.haarcascades) / CASCADE_NAME)
    candidates.append(ASSET_DIR / CASCADE_NAME)  # bundled fallback
    for path in candidates:
        if path.is_file():
            clf = cv2.CascadeClassifier(str(path))
            if not clf.empty():
                return clf
    raise RuntimeError("Haar cascade file not found (checked cv2.data and bundled assets)")


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDecodeError("File is not a decodable image")
    return img


def detect_faces(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Haar-cascade detection; boxes sorted by area (largest first)."""
    boxes = _cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(MIN_FACE_PX, MIN_FACE_PX)
    )
    boxes = [tuple(int(v) for v in b) for b in boxes]
    return sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)


def assess_face_quality(face_u8: np.ndarray, face_width_px: int, n_faces: int) -> FaceQuality:
    sharp = float(cv2.Laplacian(face_u8, cv2.CV_64F).var())
    bright = float(face_u8.mean())
    contrast = float(face_u8.std())
    reasons: list[str] = []
    if sharp < MIN_SHARPNESS:
        reasons.append("image_too_blurry")
    if not (BRIGHTNESS_RANGE[0] <= bright <= BRIGHTNESS_RANGE[1]):
        reasons.append("poor_lighting")
    if contrast < MIN_CONTRAST:
        reasons.append("low_contrast")
    if n_faces > 1:
        reasons.append("multiple_faces_largest_used")
    hard_fail = [r for r in reasons if r != "multiple_faces_largest_used"]
    return FaceQuality(not hard_fail, True, n_faces, sharp, bright, contrast, face_width_px, reasons)


def preprocess_face(image_bgr: np.ndarray, assume_cropped: bool = False) -> FacePreprocessResult:
    """Full pipeline. Quality metrics are measured on the *un-equalised* crop so lighting problems stay visible."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    if assume_cropped:
        box, n_faces = (0, 0, gray.shape[1], gray.shape[0]), 1
    else:
        boxes = detect_faces(gray)
        if not boxes:
            return FacePreprocessResult(None, None, FaceQuality(False, False, 0, reasons=["no_face_detected"]))
        box, n_faces = boxes[0], len(boxes)
    x, y, w, h = box
    crop = gray[y : y + h, x : x + w]
    crop = cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    quality = assess_face_quality(crop, w, n_faces)
    normalised = cv2.equalizeHist(crop)  # illumination normalisation
    return FacePreprocessResult(normalised, box, quality)

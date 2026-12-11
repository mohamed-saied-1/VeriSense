"""Versioned, classical biometric preprocessing and explainable descriptors.

`legacy_v1` deliberately preserves the original feature vectors for saved models.
All newly trained artifacts use `improved_v2`; inference selects the artifact's
profile so a preprocessing change cannot silently invalidate an existing model.
"""
from __future__ import annotations

import base64
import io
import math
import warnings

import numpy as np

LEGACY_PROFILE = "legacy_v1"
DEFAULT_PROFILE = "improved_v2"
FEATURE_DIMENSIONS = {
    "face_hog_v2": 8100,
    "face_lbp_v2": 10,
    "face_combined_v2": 8110,
    "improved_v2:face": 8110,
    "legacy_v1:face": 8110,
    "legacy_v1:voice": 44,
    "improved_v2:voice": 84,
    "legacy_v1:fingerprint": 22,
    "improved_v2:fingerprint": 53,
}


def _finite_feature(values, expected_dim=None, label="feature"):
    vector = np.asarray(values, dtype=np.float32).ravel()
    if not vector.size or not np.isfinite(vector).all():
        raise ValueError(f"{label} extraction produced an empty or non-finite vector.")
    if expected_dim is not None and vector.size != expected_dim:
        raise ValueError(f"{label} vector has {vector.size} values; expected {expected_dim}.")
    return vector


def _quality_warnings(values):
    result = []
    for key, predicate, message in values:
        if predicate:
            result.append(message)
    return result


# ---------------------------- Legacy compatibility -------------------------
def face_features_legacy(raw: bytes) -> tuple[np.ndarray, dict]:
    """The original grayscale/Haar/equalize/HOG+LBP pipeline (saved-model ABI)."""
    import cv2
    from skimage.feature import hog, local_binary_pattern
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("The uploaded file is not a readable image.")
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    boxes = cascade.detectMultiScale(image, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if len(boxes) == 0:
        raise ValueError("No face was detected. Use a clear, front-facing image.")
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    crop = cv2.resize(image[y:y + h, x:x + w], (128, 128), interpolation=cv2.INTER_AREA)
    crop = cv2.equalizeHist(crop)
    hvec = hog(crop, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True)
    lbp = local_binary_pattern(crop, 8, 1, method="uniform")
    hist, _ = np.histogram(lbp, bins=np.arange(0, 11), range=(0, 10), density=True)
    feat = _finite_feature(np.concatenate([hvec.astype(np.float32), hist.astype(np.float32)]), 8110, "legacy face")
    return feat, {"detected": True, "faces_detected": int(len(boxes)), "width": int(w), "height": int(h)}


def voice_features_legacy(raw: bytes) -> tuple[np.ndarray, dict]:
    """The original 44-value voice vector for already-saved model artifacts."""
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != 16000:
        from math import gcd
        g = gcd(int(sr), 16000)
        y = resample_poly(y, 16000 // g, int(sr) // g).astype(np.float32)
    duration = len(y) / 16000
    if duration < 0.8 or duration > 20:
        raise ValueError("Audio duration must be between 0.8 and 20 seconds.")
    peak = float(np.max(np.abs(y))) if len(y) else 0
    if peak < 0.008:
        raise ValueError("Audio is silent or too quiet.")
    y = y / max(peak, 1e-6)
    import librosa
    mfcc = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=20, n_fft=512, hop_length=160)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=512, hop_length=160)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=160)
    feat = _finite_feature(np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1),
                                           [zcr.mean(), zcr.std(), rms.mean(), rms.std()]]),
                           44, "legacy voice")
    return feat, {"duration_seconds": round(duration, 2), "sample_rate": 16000,
                   "peak_amplitude": round(peak, 4), "feature_profile": LEGACY_PROFILE}


def fingerprint_features_legacy(raw: bytes) -> tuple[np.ndarray, dict]:
    """The original 22-value Gabor/LBP vector retained for saved models/comparison."""
    import cv2
    from skimage.feature import local_binary_pattern
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("The uploaded file is not a readable image.")
    image = cv2.resize(image, (192, 192))
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    responses = [cv2.filter2D(enhanced, cv2.CV_32F,
                              cv2.getGaborKernel((21, 21), 4.0, theta, 10.0, 0.5, 0,
                                                 ktype=cv2.CV_32F))
                 for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)]
    lbp = local_binary_pattern(enhanced, 8, 1, method="uniform")
    hist, _ = np.histogram(lbp, bins=np.arange(0, 11), range=(0, 10), density=True)
    stats = np.array([[float(r.mean()), float(r.std()), float(np.mean(np.abs(r)))] for r in responses]).ravel()
    feat = _finite_feature(np.concatenate([stats, hist]).astype(np.float32), 22, "legacy fingerprint")
    return feat, {"width": 192, "height": 192, "gabor_orientations": 4,
                  "feature_profile": LEGACY_PROFILE}


LEGACY_EXTRACTORS = {
    "face": face_features_legacy,
    "voice": voice_features_legacy,
    "fingerprint": fingerprint_features_legacy,
}


# -------------------------------- Face v2 ----------------------------------
def _face_stages(raw: bytes, align=True):
    import cv2
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("The uploaded file is not a readable color or grayscale image.")
    h_img, w_img = image.shape[:2]
    if min(h_img, w_img) < 64:
        raise ValueError("Face image resolution must be at least 64×64 pixels.")
    if h_img * w_img > 40_000_000:
        raise ValueError("Image dimensions exceed the safe processing limit.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    noise_sigma = float(np.median(np.abs(gray.astype(np.float32) - smooth.astype(np.float32))) * 1.4826)
    lighting_adapted = contrast < 42 or brightness < 52 or brightness > 205
    detect_image = (cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
                    if lighting_adapted else gray)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("OpenCV frontal-face Haar Cascade could not be loaded.")
    boxes = cascade.detectMultiScale(detect_image, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(48, 48))
    if len(boxes) == 0:
        raise ValueError("No face was detected. Use a clear, front-facing image.")
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    if x < 0 or y < 0 or x + w > w_img or y + h > h_img or min(w, h) < 48:
        raise ValueError("Detected face crop is outside the image or too small.")
    crop = gray[y:y + h, x:x + w].copy()
    if crop.size == 0 or float(crop.std()) < 2:
        raise ValueError("Detected face crop has insufficient image contrast.")
    denoised = False
    if noise_sigma > 15:
        crop = cv2.bilateralFilter(crop, d=5, sigmaColor=18, sigmaSpace=18)
        denoised = True
    aligned = False
    alignment_note = "eye pair not reliable; no rotation applied"
    if align:
        eyes = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        if not eyes.empty():
            eye_boxes = eyes.detectMultiScale(crop, scaleFactor=1.1, minNeighbors=5,
                                              minSize=(max(8, w // 12), max(8, h // 12)))
            candidates = []
            for i, a in enumerate(eye_boxes):
                ax, ay, aw, ah = map(int, a)
                ac = (ax + aw / 2, ay + ah / 2)
                if ac[1] > h * 0.68:
                    continue
                for b in eye_boxes[i + 1:]:
                    bx, by, bw, bh = map(int, b)
                    bc = (bx + bw / 2, by + bh / 2)
                    left, right = sorted((ac, bc), key=lambda q: q[0])
                    separation = right[0] - left[0]
                    angle = math.degrees(math.atan2(right[1] - left[1], separation))
                    if separation >= w * 0.16 and abs(angle) <= 18 and abs(left[1] - right[1]) <= h * 0.22:
                        candidates.append((separation, angle))
            if candidates:
                _, angle = max(candidates)
                matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
                crop = cv2.warpAffine(crop, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT_101)
                aligned = True
                alignment_note = f"eye-line rotation applied ({angle:.2f} degrees)"
    resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA if w >= 128 and h >= 128 else cv2.INTER_CUBIC)
    input_brightness = float(resized.mean())
    input_contrast = float(resized.std())
    enhanced = resized
    if input_contrast < 42 or input_brightness < 52 or input_brightness > 205:
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    warnings_list = _quality_warnings([
        ("blur", blur < 20, "Low sharpness: Laplacian variance below 20."),
        ("brightness", brightness < 35 or brightness > 225, "Extreme image brightness; review lighting."),
        ("contrast", contrast < 12, "Very low image contrast."),
        ("crop_area", (w * h) / (w_img * h_img) < 0.04, "Detected face occupies a small image area."),
    ])
    quality = {
        "detected": True, "faces_detected": int(len(boxes)), "width": int(w), "height": int(h),
        "source_width": int(w_img), "source_height": int(h_img),
        "blur_laplacian_variance": round(blur, 3), "brightness_mean": round(brightness, 2),
        "contrast_std": round(contrast, 2), "noise_sigma_estimate": round(noise_sigma, 2),
        "lighting_adaptation": "CLAHE" if lighting_adapted else "not needed",
        "denoising": "mild bilateral filter" if denoised else "not needed",
        "alignment": alignment_note, "aligned": aligned, "warnings": warnings_list,
        "feature_profile": DEFAULT_PROFILE,
    }
    return {"original": gray, "detected_crop": crop, "resized": resized, "enhanced": enhanced}, quality


def _face_descriptor(stages, descriptor="combined"):
    from skimage.feature import hog, local_binary_pattern
    image = stages["enhanced"]
    hvec, hog_vis = hog(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                        block_norm="L2-Hys", feature_vector=True, visualize=True)
    lbp = local_binary_pattern(image, 8, 1, method="uniform")
    hist, _ = np.histogram(lbp, bins=np.arange(0, 11), range=(0, 10), density=True)
    if descriptor == "hog":
        vector, expected = hvec, 8100
    elif descriptor == "lbp":
        vector, expected = hist, 10
    else:
        vector, expected = np.concatenate([hvec, hist]), 8110
    vector = _finite_feature(vector, expected, f"face {descriptor}")
    hog_vis = np.asarray(hog_vis, dtype=np.float32)
    hog_vis = np.clip(hog_vis / max(float(hog_vis.max()), 1e-8) * 255, 0, 255).astype(np.uint8)
    lbp_vis = np.clip(lbp / 9.0 * 255, 0, 255).astype(np.uint8)
    return vector, {"hog_visualization": hog_vis, "lbp_visualization": lbp_vis}


def face_features(raw: bytes) -> tuple[np.ndarray, dict]:
    stages, quality = _face_stages(raw)
    vector, _ = _face_descriptor(stages)
    quality.update({"feature_dimension": 8110, "feature_blocks": {"hog": 8100, "lbp": 10}})
    return vector, quality


def detect_face_regions(raw: bytes):
    """Return actual Haar detections for camera scan gating without preview images."""
    import cv2
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("The camera frame is not a readable image.")
    height, width = image.shape[:2]
    if min(height, width) < 64 or height * width > 40_000_000:
        raise ValueError("Camera frame dimensions are outside the supported range.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness, contrast = float(gray.mean()), float(gray.std())
    detect_image = (cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
                    if contrast < 42 or brightness < 52 or brightness > 205 else gray)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("OpenCV frontal-face Haar Cascade could not be loaded.")
    boxes = cascade.detectMultiScale(detect_image, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(48, 48))
    return {
        "detected": bool(len(boxes)),
        "faces_detected": int(len(boxes)),
        "source_width": int(width),
        "source_height": int(height),
        "boxes": [{"x": int(x), "y": int(y), "width": int(w), "height": int(h)}
                  for x, y, w, h in boxes],
    }


def face_features_hog(raw: bytes) -> tuple[np.ndarray, dict]:
    stages, quality = _face_stages(raw)
    vector, _ = _face_descriptor(stages, "hog")
    quality.update({"feature_dimension": 8100, "descriptor": "HOG"})
    return vector, quality


def face_features_lbp(raw: bytes) -> tuple[np.ndarray, dict]:
    stages, quality = _face_stages(raw)
    vector, _ = _face_descriptor(stages, "lbp")
    quality.update({"feature_dimension": 10, "descriptor": "uniform LBP histogram"})
    return vector, quality


# -------------------------------- Voice v2 ---------------------------------
def _read_audio(raw: bytes):
    import soundfile as sf
    from scipy.signal import resample_poly
    try:
        y, source_sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as exc:
        raise ValueError("Audio is corrupt or uses an unsupported encoding.") from exc
    if y.ndim != 2 or y.shape[0] == 0 or y.shape[1] == 0 or not np.isfinite(y).all():
        raise ValueError("Audio is empty or contains non-finite values.")
    if int(source_sr) < 4000 or int(source_sr) > 192000:
        raise ValueError("Audio sample rate must be between 4 kHz and 192 kHz.")
    clipping_ratio = float(np.mean(np.abs(y) >= 0.999))
    y = y.mean(axis=1)
    dc_offset = float(np.mean(y))
    y = y - dc_offset
    if int(source_sr) != 16000:
        from math import gcd
        g = gcd(int(source_sr), 16000)
        y = resample_poly(y, 16000 // g, int(source_sr) // g).astype(np.float32)
    y = np.asarray(y, dtype=np.float32)
    if not np.isfinite(y).all():
        raise ValueError("Audio resampling produced non-finite samples.")
    duration = len(y) / 16000
    if duration < 0.8 or duration > 20:
        raise ValueError("Audio duration must be between 0.8 and 20 seconds.")
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak < 0.008:
        raise ValueError("Audio is silent or too quiet.")
    return y, int(source_sr), peak, clipping_ratio, dc_offset


def _voice_activity(y, sample_rate=16000, frame_length=400, hop_length=160):
    """Energy/ZCR VAD with an adaptive quiet-frame floor and a short hangover."""
    padded = np.pad(y, (frame_length // 2, frame_length // 2), mode="reflect")
    starts = np.arange(0, max(1, len(y)), hop_length)
    rms, zcr = [], []
    for start in starts:
        frame = padded[start:start + frame_length]
        if len(frame) < frame_length:
            frame = np.pad(frame, (0, frame_length - len(frame)))
        rms.append(float(np.sqrt(np.mean(frame * frame))))
        signs = np.signbit(frame)
        zcr.append(float(np.mean(signs[1:] != signs[:-1])))
    rms = np.asarray(rms, dtype=np.float32)
    zcr = np.asarray(zcr, dtype=np.float32)
    low_energy = float(np.percentile(rms, 10))
    upper_energy = float(np.percentile(rms, 90))
    # If the recording has no quiet frames, do not mistake continuous speech for
    # its own noise floor. In that case use a conservative relative energy gate.
    if upper_energy > max(low_energy * 2.5, low_energy + 0.005):
        floor = low_energy
        threshold = max(floor * 2.2, upper_energy * 0.025, 0.0015)
    else:
        floor = low_energy * 0.25
        threshold = max(upper_energy * 0.12, 0.0015)
    active = rms >= threshold
    # Close short gaps and remove isolated energy spikes, without filtering audio.
    smoothed = np.convolve(active.astype(np.float32), np.ones(5, dtype=np.float32), mode="same") >= 3
    if np.count_nonzero(smoothed) < 12:
        fallback = max(floor * 1.3, float(np.max(rms)) * 0.008, 0.001)
        smoothed = rms >= fallback
        smoothed = np.convolve(smoothed.astype(np.float32), np.ones(3, dtype=np.float32), mode="same") >= 2
        threshold = fallback
    active_duration = float(np.count_nonzero(smoothed) * hop_length / sample_rate)
    if active_duration < 0.15:
        raise ValueError("No sustained speech-like activity was detected; check for silence or noise-only audio.")
    return rms, zcr, smoothed, floor, threshold


def _classical_mfcc(y, sample_rate=16000, n_mfcc=20, n_fft=512, hop_length=160):
    """Deterministic log-mel MFCCs using only NumPy/SciPy (no JIT/runtime cache)."""
    from scipy.fft import dct
    y = np.asarray(y, dtype=np.float32)
    padded = np.pad(y, (n_fft // 2, n_fft // 2), mode="reflect")
    starts = np.arange(0, max(1, len(y)), hop_length)
    frames = np.stack([padded[s:s + n_fft] for s in starts])
    frames *= np.hanning(n_fft).astype(np.float32)[None, :]
    power = (np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2).astype(np.float32)
    bins = n_fft // 2 + 1
    mel_max = 2595.0 * np.log10(1.0 + (sample_rate / 2) / 700.0)
    mel_points = np.linspace(0.0, mel_max, 42)
    hz_points = 700.0 * (10 ** (mel_points / 2595.0) - 1.0)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    filters = np.zeros((40, bins), dtype=np.float32)
    for m in range(1, 41):
        left, center, right = bin_points[m - 1:m + 2]
        center = max(center, left + 1)
        right = max(right, center + 1)
        for k in range(max(0, left), min(center, bins)):
            filters[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(max(0, center), min(right, bins)):
            filters[m - 1, k] = (right - k) / max(right - center, 1)
    log_mel = np.log(np.maximum(power @ filters.T, 1e-10))
    coefficients = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc].T
    delta = np.gradient(coefficients, axis=1).astype(np.float32)
    return coefficients.astype(np.float32), delta


def _voice_stages(raw: bytes):
    y, source_sr, peak, clipping_ratio, dc_offset = _read_audio(raw)
    original_duration = len(y) / 16000
    frame_rms, frame_zcr, active, noise_rms, vad_threshold = _voice_activity(y)
    hop = 160
    active_indices = np.flatnonzero(active)
    first = max(0, int(active_indices[0] * hop - 1600))
    last = min(len(y), int(active_indices[-1] * hop + 1600))
    trimmed = y[first:last]
    normalized = trimmed / max(float(np.max(np.abs(trimmed))), 1e-8)
    # MFCC and derivatives are measured on the VAD-trimmed waveform. No neural
    # enhancement or destructive spectral subtraction is applied.
    mfcc, delta = _classical_mfcc(normalized, sample_rate=16000, n_mfcc=20,
                                  n_fft=512, hop_length=160)
    # Keep diagnostic signal statistics on the same 512-sample / 160-sample grid.
    local_rms, local_zcr, _, _, _ = _voice_activity(normalized, frame_length=512, hop_length=160)
    if active.size != mfcc.shape[1]:
        active_mfcc = np.interp(np.linspace(0, max(0, active.size - 1), mfcc.shape[1]),
                                np.arange(active.size), active.astype(np.float32)) >= 0.5
    else:
        active_mfcc = active
    if not np.any(active_mfcc):
        active_mfcc = np.ones(mfcc.shape[1], dtype=bool)
    # MFCC frame offsets include centered padding; align by cropping the VAD mask
    # to each frame sequence for ZCR/RMS summaries.
    zmask = active_mfcc[:len(local_zcr)] if len(active_mfcc) >= len(local_zcr) else np.ones(len(local_zcr), bool)
    rmask = active_mfcc[:len(local_rms)] if len(active_mfcc) >= len(local_rms) else np.ones(len(local_rms), bool)
    vad_mfcc = mfcc[:, active_mfcc]
    delta_active = delta[:, active_mfcc]
    if vad_mfcc.shape[1] < 2:
        vad_mfcc, delta_active = mfcc, delta
    feat = np.concatenate([
        vad_mfcc.mean(axis=1), vad_mfcc.std(axis=1),
        delta_active.mean(axis=1), delta_active.std(axis=1),
        [local_zcr[zmask].mean(), local_zcr[zmask].std(),
         local_rms[rmask].mean(), local_rms[rmask].std()],
    ])
    feat = _finite_feature(feat, 84, "improved voice")
    voiced_duration = float(np.count_nonzero(active) * hop / 16000)
    silence_ratio = float(1 - np.mean(active))
    active_rms = float(np.sqrt(np.mean(frame_rms[active] ** 2)))
    estimated_snr = float(20 * np.log10(max(active_rms, 1e-8) / max(noise_rms, 1e-8)))
    warnings_list = _quality_warnings([
        ("clipping", clipping_ratio > 0.01, "Clipping detected in more than 1% of input channel samples."),
        ("silence", silence_ratio > 0.65, "More than 65% of frames were classified as inactive."),
        ("short_voice", voiced_duration < 0.5, "Less than 0.5 seconds of active speech-like audio."),
        ("snr", estimated_snr < 8, "Estimated speech-to-noise ratio is below 8 dB."),
    ])
    quality = {
        "sample_rate": 16000, "source_sample_rate": source_sr,
        "duration_seconds": round(original_duration, 3),
        "trimmed_duration_seconds": round(len(trimmed) / 16000, 3),
        "voiced_duration_seconds": round(voiced_duration, 3),
        "peak_amplitude": round(peak, 5), "clipped_sample_ratio": round(clipping_ratio, 6),
        "dc_offset": round(dc_offset, 6), "estimated_noise_rms": round(noise_rms, 6),
        "estimated_snr_db": round(estimated_snr, 2), "silence_ratio": round(silence_ratio, 4),
        "vad": "adaptive frame RMS energy, 25 ms frames / 10 ms hop, 50 ms hangover smoothing",
        "noise_reduction": "not applied; VAD trims inactive edges to avoid altering speaker timbre",
        "feature_dimension": 84,
        "feature_blocks": {"mfcc_mean_std": 40, "delta_mfcc_mean_std": 40, "zcr_mean_std": 2, "rms_mean_std": 2},
        "warnings": warnings_list, "feature_profile": DEFAULT_PROFILE,
    }
    previews = {
        "original_waveform": y,
        "cleaned_waveform": trimmed,
        "frame_rms": frame_rms,
        "frame_zcr": frame_zcr,
        "vad_mask": active,
        "vad_threshold": vad_threshold,
        "mfcc": vad_mfcc,
        "mfcc_delta": delta_active,
        "local_rms": local_rms,
        "local_zcr": local_zcr,
        "sample_rate": 16000,
    }
    return feat, quality, previews


def voice_features(raw: bytes) -> tuple[np.ndarray, dict]:
    vector, quality, _ = _voice_stages(raw)
    return vector, quality


# ------------------------------ Fingerprint v2 ----------------------------
def _fingerprint_process(raw: bytes):
    import cv2
    from skimage.feature import local_binary_pattern
    from skimage.morphology import skeletonize
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2:
        raise ValueError("The uploaded file is not a readable fingerprint image.")
    h0, w0 = image.shape
    if min(h0, w0) < 96:
        raise ValueError("Fingerprint images must be at least 96×96 pixels.")
    if h0 * w0 > 40_000_000:
        raise ValueError("Image dimensions exceed the safe processing limit.")
    source_blur = float(cv2.Laplacian(image, cv2.CV_64F).var())
    source_contrast = float(image.std())
    normalized = cv2.resize(image, (192, 192), interpolation=cv2.INTER_AREA if max(h0, w0) > 192 else cv2.INTER_CUBIC)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(normalized)

    # Foreground segmentation from local ridge texture; keep the largest joined ROI.
    tile = 12
    block_std = np.zeros((192 // tile, 192 // tile), dtype=np.float32)
    for by in range(block_std.shape[0]):
        for bx in range(block_std.shape[1]):
            patch = enhanced[by * tile:(by + 1) * tile, bx * tile:(bx + 1) * tile]
            block_std[by, bx] = float(patch.std())
    positive = block_std[block_std > 1]
    texture_cut = max(4.0, float(np.percentile(positive, 30)) if positive.size else 4.0)
    coarse = (block_std >= texture_cut).astype(np.uint8)
    coarse = cv2.morphologyEx(coarse, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.resize(coarse, (192, 192), interpolation=cv2.INTER_NEAREST) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8) * 255
    foreground_ratio = float(np.mean(mask > 0))
    if foreground_ratio < 0.04:
        raise ValueError("Fingerprint foreground could not be segmented; use a clear scanner image.")
    if foreground_ratio > 0.96:
        # Keep processing, but flag that the segmentation probably included the background.
        segmentation_warning = "Foreground mask covers nearly the entire image."
    else:
        segmentation_warning = None

    gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
    grid = 12
    gh, gw = 192 // grid, 192 // grid
    orientation = np.zeros((gh, gw), dtype=np.float32)
    coherence = np.zeros((gh, gw), dtype=np.float32)
    for by in range(gh):
        for bx in range(gw):
            ys = slice(by * grid, (by + 1) * grid)
            xs = slice(bx * grid, (bx + 1) * grid)
            if np.mean(mask[ys, xs] > 0) < 0.35:
                continue
            ax, ay = gx[ys, xs], gy[ys, xs]
            v1 = float(np.sum(2 * ax * ay))
            v2 = float(np.sum(ax * ax - ay * ay))
            denom = float(np.sum(ax * ax + ay * ay)) + 1e-8
            orientation[by, bx] = (0.5 * np.arctan2(v1, v2) + np.pi / 2) % np.pi
            coherence[by, bx] = min(1.0, float(np.hypot(v1, v2) / denom))

    frequencies = []
    for by in range(1, gh - 1):
        for bx in range(1, gw - 1):
            if coherence[by, bx] < 0.08 or np.mean(mask[by * grid:(by + 1) * grid,
                                                         bx * grid:(bx + 1) * grid] > 0) < 0.5:
                continue
            cy, cx = by * grid + grid // 2, bx * grid + grid // 2
            patch = enhanced[max(0, cy - 16):min(192, cy + 16), max(0, cx - 16):min(192, cx + 16)]
            angle = float(orientation[by, bx])
            matrix = cv2.getRotationMatrix2D((patch.shape[1] / 2, patch.shape[0] / 2),
                                              -math.degrees(angle), 1.0)
            aligned = cv2.warpAffine(patch, matrix, (patch.shape[1], patch.shape[0]),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            profile = aligned.mean(axis=1).astype(np.float32)
            profile -= profile.mean()
            ac = np.correlate(profile, profile, mode="full")[len(profile) - 1:]
            if ac[0] <= 1e-8:
                continue
            ac /= ac[0]
            search = ac[3:min(18, len(ac))]
            if search.size:
                lag = int(np.argmax(search)) + 3
                if 3 <= lag <= 16 and ac[lag] > 0.12:
                    frequencies.append(1.0 / lag)
    ridge_frequency = float(np.median(frequencies)) if frequencies else None
    ridge_period = 1.0 / ridge_frequency if ridge_frequency else 10.0

    # Four-direction Gabor bank; frequency follows the image estimate when usable.
    responses = []
    for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        kernel = cv2.getGaborKernel((21, 21), 4.0, theta, float(np.clip(ridge_period, 5, 16)),
                                    0.5, 0, ktype=cv2.CV_32F)
        responses.append(cv2.filter2D(enhanced.astype(np.float32), cv2.CV_32F, kernel))
    abs_responses = [np.abs(r) for r in responses]
    ridge_response = np.maximum.reduce(abs_responses)
    values = ridge_response[mask > 0]
    lo, hi = (np.percentile(values, [2, 98]) if values.size else (0.0, 1.0))
    enhanced_ridges = np.clip((ridge_response - lo) / max(float(hi - lo), 1e-6) * 255, 0, 255).astype(np.uint8)
    enhanced_ridges[mask == 0] = 0
    binary = cv2.adaptiveThreshold(enhanced_ridges, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 21, -2)
    binary[mask == 0] = 0
    # Ensure ridges are represented as foreground for skeletonization.
    inside_mean = float(binary[mask > 0].mean()) if np.any(mask) else 255.0
    if inside_mean > 127:
        binary = 255 - binary
        binary[mask == 0] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary[mask == 0] = 0
    skeleton = skeletonize(binary > 0)
    minutiae = _extract_minutiae(skeleton, mask, orientation, coherence, grid)
    lbp = local_binary_pattern(enhanced_ridges, 8, 1, method="uniform")
    lbp_hist, _ = np.histogram(lbp[mask > 0], bins=np.arange(0, 11), range=(0, 10), density=True)
    lbp_hist = np.nan_to_num(lbp_hist, nan=0.0)
    descriptors = _minutiae_descriptor(minutiae, frequencies, ridge_response, mask, orientation, coherence, grid,
                                       lbp_hist, source_blur, source_contrast, foreground_ratio)
    warnings_list = _quality_warnings([
        ("blur", source_blur < 15, "Low ridge sharpness: Laplacian variance below 15."),
        ("contrast", source_contrast < 10, "Fingerprint image has very low contrast."),
        ("few_minutiae", len(minutiae) < 8, "Fewer than eight quality-filtered minutiae were found."),
        ("frequency", ridge_frequency is None, "Ridge frequency was unreliable; default Gabor period was used."),
        ("segmentation", segmentation_warning is not None, segmentation_warning or ""),
    ])
    quality = {
        "source_width": int(w0), "source_height": int(h0), "width": 192, "height": 192,
        "blur_laplacian_variance": round(source_blur, 3), "contrast_std": round(source_contrast, 3),
        "foreground_ratio": round(foreground_ratio, 4), "ridge_frequency_cycles_per_pixel": ridge_frequency,
        "ridge_period_pixels": round(float(ridge_period), 3),
        "orientation_grid": f"{grid}x{grid} blocks", "orientation_estimation": "structure tensor with coherence weighting",
        "gabor_orientations": 4, "binarization": "adaptive Gaussian threshold",
        "morphology": "3x3 elliptical opening and closing", "skeletonization": "scikit-image skeletonize",
        "minutiae_count": len(minutiae), "minutiae_endings": sum(m[3] == 1 for m in minutiae),
        "minutiae_bifurcations": sum(m[3] == 3 for m in minutiae),
        "minutiae_filter": "border margin, foreground membership, coherence, 8px non-maximum suppression",
        "feature_dimension": 53, "warnings": warnings_list, "feature_profile": DEFAULT_PROFILE,
    }
    stages = {"original": image, "enhanced": enhanced, "segmentation_mask": mask,
              "ridge_enhanced": enhanced_ridges, "binarized": binary,
              "skeleton": skeleton.astype(np.uint8) * 255,
              "minutiae_overlay": _draw_minutiae(image, minutiae)}
    return descriptors, quality, stages, minutiae


def _extract_minutiae(skeleton, mask, orientation, coherence, grid):
    h, w = skeleton.shape
    points = []
    for y in range(2, h - 2):
        for x in range(2, w - 2):
            if not skeleton[y, x] or not mask[y, x]:
                continue
            ring = [skeleton[y - 1, x], skeleton[y - 1, x + 1], skeleton[y, x + 1],
                    skeleton[y + 1, x + 1], skeleton[y + 1, x], skeleton[y + 1, x - 1],
                    skeleton[y, x - 1], skeleton[y - 1, x - 1]]
            crossing = 0.5 * sum(bool(ring[i]) != bool(ring[(i + 1) % 8]) for i in range(8))
            kind = 1 if crossing == 1 else 3 if crossing == 3 else 0
            if not kind:
                continue
            gy, gx = min(orientation.shape[0] - 1, y // grid), min(orientation.shape[1] - 1, x // grid)
            coh = float(coherence[gy, gx])
            if coh < 0.04:
                continue
            points.append((float(x), float(y), float(orientation[gy, gx]), kind, coh))
    # Keep high-coherence points first and suppress unstable neighboring crossings.
    points.sort(key=lambda p: p[4], reverse=True)
    kept = []
    for point in points:
        if all((point[0] - old[0]) ** 2 + (point[1] - old[1]) ** 2 >= 64 for old in kept):
            kept.append(point)
    return kept


def _minutiae_descriptor(minutiae, frequencies, response, mask, orientation, coherence, grid,
                          lbp_hist, blur, contrast, foreground_ratio):
    diag = math.sqrt(192 ** 2 + 192 ** 2)
    dist_hist = np.zeros(8, dtype=np.float32)
    relative_angle_hist = np.zeros(8, dtype=np.float32)
    type_hist = np.zeros(3, dtype=np.float32)
    radial_hist = np.zeros(8, dtype=np.float32)
    if minutiae:
        coords = np.asarray([[m[0], m[1]] for m in minutiae], dtype=np.float32)
        center = coords.mean(axis=0)
        radii = np.linalg.norm(coords - center, axis=1) / (diag / 2)
        radial_hist, _ = np.histogram(np.clip(radii, 0, 1), bins=8, range=(0, 1), density=False)
        if radial_hist.sum():
            radial_hist = radial_hist / radial_hist.sum()
    frequency_hist, _ = np.histogram(frequencies, bins=6, range=(0.05, 0.35), density=False)
    frequency_hist = frequency_hist.astype(np.float32)
    if frequency_hist.sum():
        frequency_hist /= frequency_hist.sum()
    for i, a in enumerate(minutiae):
        for b in minutiae[i + 1:]:
            distance = min(1.0, math.hypot(a[0] - b[0], a[1] - b[1]) / diag)
            dist_hist[min(7, int(distance * 8))] += 1
            delta = abs((a[2] - b[2] + np.pi / 2) % np.pi - np.pi / 2) / (np.pi / 2)
            relative_angle_hist[min(7, int(delta * 8))] += 1
            pair_type = 0 if a[3] == b[3] == 1 else 2 if a[3] == b[3] == 3 else 1
            type_hist[pair_type] += 1
    for hist in (dist_hist, relative_angle_hist, type_hist):
        if hist.sum():
            hist /= hist.sum()
    resp = response[mask > 0]
    response_stats = [float(resp.mean()) if resp.size else 0.0,
                      float(resp.std()) if resp.size else 0.0,
                      float(np.mean(np.abs(resp))) if resp.size else 0.0]
    coh_values = coherence[coherence > 0]
    orientation_coherence = float(coh_values.mean()) if coh_values.size else 0.0
    vector = np.concatenate([
        response_stats, np.asarray(lbp_hist, dtype=np.float32),
        frequency_hist,
        dist_hist, relative_angle_hist, type_hist, radial_hist,
        np.asarray([min(1.0, len(minutiae) / 100), min(1.0, sum(m[3] == 1 for m in minutiae) / 50),
                    min(1.0, sum(m[3] == 3 for m in minutiae) / 50),
                    min(1.0, blur / 1000), min(1.0, contrast / 80), foreground_ratio,
                    orientation_coherence], dtype=np.float32),
    ])
    return _finite_feature(vector, 53, "improved fingerprint")


def _draw_minutiae(original, minutiae):
    import cv2
    canvas = cv2.resize(original, (192, 192), interpolation=cv2.INTER_AREA)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for x, y, angle, kind, _ in minutiae:
        center = (int(x), int(y))
        cv2.circle(canvas, center, 2, (30, 230, 255) if kind == 1 else (255, 170, 30), -1)
        end = (int(x + 7 * math.cos(angle)), int(y + 7 * math.sin(angle)))
        cv2.line(canvas, center, end, (30, 230, 255), 1)
    return canvas


def match_minutiae(reference, probe, distance_tolerance=8.0, orientation_tolerance_degrees=25.0):
    """Rigid rotation/translation-tolerant one-to-one minutiae consensus score.

    Each point is `(x, y, ridge_angle_radians, crossing_number, quality)`. This
    classical RANSAC-like matcher is diagnostic and is not the trained verifier's
    acceptance rule unless a future model is explicitly calibrated for it.
    """
    from scipy.spatial import cKDTree
    ref = [p for p in reference if len(p) >= 4]
    qry = [p for p in probe if len(p) >= 4]
    if not ref or not qry:
        return {"score": 0.0, "matches": 0, "reference_count": len(ref), "probe_count": len(qry)}
    qtree = cKDTree(np.asarray([[p[0], p[1]] for p in qry], dtype=np.float64))
    ref_angles = np.asarray([p[2] for p in ref])
    qry_angles = np.asarray([p[2] for p in qry])
    ref_xy = np.asarray([[p[0], p[1]] for p in ref], dtype=np.float64)
    qry_xy = np.asarray([[p[0], p[1]] for p in qry], dtype=np.float64)
    best = 0
    angle_tol = math.radians(orientation_tolerance_degrees)
    for ri, rp in enumerate(ref):
        for qi, qp in enumerate(qry):
            if rp[3] != qp[3]:
                continue
            rotation = (qp[2] - rp[2] + np.pi / 2) % np.pi - np.pi / 2
            c, s = math.cos(rotation), math.sin(rotation)
            rot = np.array([[c, -s], [s, c]])
            transformed = (ref_xy - ref_xy[ri]) @ rot.T + qry_xy[qi]
            used = set()
            count = 0
            for idx, point in enumerate(transformed):
                if ref[idx][3] not in (1, 3):
                    continue
                candidates = qtree.query_ball_point(point, distance_tolerance)
                candidates = [j for j in candidates if j not in used and ref[idx][3] == qry[j][3]
                              and abs((ref_angles[idx] + rotation - qry_angles[j] + np.pi / 2) % np.pi - np.pi / 2) <= angle_tol]
                if candidates:
                    chosen = min(candidates, key=lambda j: np.linalg.norm(qry_xy[j] - point))
                    used.add(chosen)
                    count += 1
            best = max(best, count)
    denom = max(len(ref), len(qry))
    return {"score": float(best / denom), "matches": int(best),
            "reference_count": len(ref), "probe_count": len(qry),
            "rotation_translation_tolerant": True}


def fingerprint_features(raw: bytes) -> tuple[np.ndarray, dict]:
    vector, quality, _, _ = _fingerprint_process(raw)
    return vector, quality


# ---------------------------- Shared public API ---------------------------
EXTRACTORS = {"face": face_features, "voice": voice_features, "fingerprint": fingerprint_features}


def extract_features(modality: str, raw: bytes, profile: str = DEFAULT_PROFILE):
    if modality not in EXTRACTORS:
        raise ValueError(f"Unsupported modality: {modality}")
    if profile == LEGACY_PROFILE:
        return LEGACY_EXTRACTORS[modality](raw)
    if modality == "face" and profile == "face_hog_v2":
        return face_features_hog(raw)
    if modality == "face" and profile == "face_lbp_v2":
        return face_features_lbp(raw)
    if profile not in (DEFAULT_PROFILE, "face_combined_v2"):
        raise ValueError(f"Unsupported {modality} feature profile: {profile}")
    return EXTRACTORS[modality](raw)


def early_fusion(face: np.ndarray, voice: np.ndarray) -> np.ndarray:
    """L2-normalize modality descriptors independently, then concatenate."""
    face = np.asarray(face, dtype=np.float32).ravel()
    voice = np.asarray(voice, dtype=np.float32).ravel()
    if not face.size or not voice.size or not np.isfinite(face).all() or not np.isfinite(voice).all():
        raise ValueError("Fusion requires finite, non-empty face and voice feature vectors.")
    face = face / max(float(np.linalg.norm(face)), 1e-8)
    voice = voice / max(float(np.linalg.norm(voice)), 1e-8)
    return _finite_feature(np.concatenate([face, voice]), len(face) + len(voice), "early fusion")


def _png_data_uri(image):
    import cv2
    arr = np.asarray(image)
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * 255
    elif arr.dtype != np.uint8:
        arr = np.nan_to_num(arr)
        lo, hi = np.percentile(arr, [1, 99]) if arr.size else (0, 1)
        arr = np.clip((arr - lo) / max(float(hi - lo), 1e-8) * 255, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", arr)
    if not ok:
        raise ValueError("Could not encode preprocessing preview image.")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def preprocessing_preview(modality: str, raw: bytes, profile: str = DEFAULT_PROFILE):
    """Return real preprocessing outputs for API/UI inspection; no decisions."""
    allowed = {
        "face": (LEGACY_PROFILE, DEFAULT_PROFILE, "face_hog_v2", "face_lbp_v2", "face_combined_v2"),
        "voice": (LEGACY_PROFILE, DEFAULT_PROFILE),
        "fingerprint": (LEGACY_PROFILE, DEFAULT_PROFILE),
    }
    if modality not in allowed:
        raise ValueError(f"Unsupported preview modality: {modality}")
    if profile not in allowed[modality]:
        raise ValueError(f"Unsupported {modality} preview profile: {profile}")
    if modality == "face" and profile != LEGACY_PROFILE:
        stages, quality = _face_stages(raw)
        features, visuals = _face_descriptor(stages, "hog" if profile == "face_hog_v2" else
                                             "lbp" if profile == "face_lbp_v2" else "combined")
        return {"modality": modality, "profile": profile, "feature_dimension": int(features.size),
                "quality": quality, "previews": {k: _png_data_uri(v) for k, v in {
                    "original": stages["original"], "detected_face": stages["detected_crop"],
                    "enhanced_face": stages["enhanced"], "hog_visualization": visuals["hog_visualization"],
                    "lbp_visualization": visuals["lbp_visualization"],
                }.items()}}
    if modality == "voice" and profile != LEGACY_PROFILE:
        features, quality, stages = _voice_stages(raw)
        def decimate(a, limit=600):
            a = np.asarray(a).ravel()
            return a[np.linspace(0, len(a) - 1, min(limit, len(a)), dtype=int)].astype(float).tolist() if len(a) else []
        vad = stages["vad_mask"]
        regions = []
        on = None
        for i, active in enumerate(vad):
            if active and on is None:
                on = i
            elif not active and on is not None:
                regions.append([round(on * 0.01, 3), round(i * 0.01, 3)])
                on = None
        if on is not None:
            regions.append([round(on * 0.01, 3), round(len(vad) * 0.01, 3)])
        mfcc = stages["mfcc"]
        scaled = np.clip((mfcc - np.percentile(mfcc, 2)) /
                         max(float(np.percentile(mfcc, 98) - np.percentile(mfcc, 2)), 1e-8) * 255,
                         0, 255).astype(np.uint8)
        mfcc_png = _png_data_uri(cv2_colormap(scaled))
        return {"modality": modality, "profile": profile, "feature_dimension": int(features.size),
                "quality": quality, "waveforms": {
                    "original": decimate(stages["original_waveform"]),
                    "cleaned": decimate(stages["cleaned_waveform"]),
                    "vad_regions_seconds": regions,
                    "zcr": decimate(stages["local_zcr"], 200), "rms": decimate(stages["local_rms"], 200),
                    "frame_seconds": 0.01,
                }, "previews": {"mfcc": mfcc_png}}
    if modality == "fingerprint" and profile != LEGACY_PROFILE:
        features, quality, stages, minutiae = _fingerprint_process(raw)
        return {"modality": modality, "profile": profile, "feature_dimension": int(features.size),
                "quality": quality, "minutiae": [{"x": round(m[0], 2), "y": round(m[1], 2),
                         "angle": round(m[2], 4), "type": "ending" if m[3] == 1 else "bifurcation",
                         "quality": round(m[4], 3)} for m in minutiae],
                "previews": {k: _png_data_uri(v) for k, v in stages.items()}}
    features, quality = extract_features(modality, raw, profile)
    return {"modality": modality, "profile": profile, "feature_dimension": int(features.size),
            "quality": quality, "previews": {}}


def cv2_colormap(gray):
    import cv2
    return cv2.applyColorMap(np.asarray(gray, dtype=np.uint8), cv2.COLORMAP_TURBO)

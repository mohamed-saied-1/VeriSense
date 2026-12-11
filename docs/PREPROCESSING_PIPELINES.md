# VeriSense preprocessing and feature extraction

> **Decision protocol update (2026-11-07):** The extractor descriptions below remain applicable. Model validation, threshold selection, and inference now use the shared `gallery_mean_v1` mean-gallery protocol described in [GALLERY_VERIFICATION_PROTOCOL.md](GALLERY_VERIFICATION_PROTOCOL.md). Historical references here to a validation-selected candidate should be read as gallery-trial validation; old pair-threshold artifacts remain legacy and are rejected by the new verification routes.

## Scope and status

This document describes the code currently in `backend/app/features.py`, `backend/app/dataset_audit.py`, `backend/app/verification.py`, and the corresponding endpoints in `backend/app/main.py`. Processing is classical signal processing and handcrafted feature extraction. No neural network, pretrained embedding, or learned speech enhancement was added.

The implementation has two named profiles:

- `legacy_v1` preserves the original extractor for model files that predate profile metadata.
- `improved_v2` is the default for new enrollment, model training, inference without an existing artifact, and dataset audits. Face comparison profiles also include `face_hog_v2`, `face_lbp_v2`, and `face_combined_v2`.

New model artifacts store their selected profile. Inference reads that profile and uses it for both the probe and enrolled reference samples. A legacy artifact without the metadata is deliberately interpreted as `legacy_v1`; this avoids silently feeding a saved classifier a changed voice or fingerprint vector. Feature extraction itself does not fit statistics across the dataset. The `StandardScaler` is inside the model's scikit-learn pipeline and is fitted only on training-participant pair vectors.

| Area | Implemented stages | Verification status / limits |
|---|---|---|
| Face | Input checks, Haar detection, crop checks, quality measures, conditional denoising/lighting adaptation, optional eye-line rotation, HOG and uniform LBP | Unit-tested descriptor sizes and invalid bytes. Real-world detection, alignment stability, and biometric accuracy are not established by those tests. |
| Voice | File validation, mono mix, DC removal, resampling, clipping and silence measures, energy VAD, edge trimming, classical MFCC/delta, ZCR/RMS statistics | Synthetic WAV and silence tests pass. VAD is a simple energy gate and is not a general-purpose speech detector. No noise reduction is performed. |
| Fingerprint | Segmentation, orientation/coherence, ridge-period estimate, Gabor bank, adaptive binarization, morphology, skeleton, crossing-number minutiae and descriptor | Synthetic structure and translation matching tests pass. No genuine fingerprint dataset validation; matcher is diagnostic and not the production model's acceptance rule. |
| Dataset audit | File/path checks, content hashes, extraction and finite-vector checks, counts, session gaps, quality warnings, review-only outliers | Synthetic integrity tests pass. Audit is read-only; it does not correct or delete data. |
| Visual previews | Backend-produced face/voice/fingerprint processing outputs through `POST /api/preprocess/{modality}`; verification page has an input review panel | API and UI compile. No claim that previews improve identity accuracy. |
| Experiments | Validation-only comparison of preprocessing profile × SVM/RF, followed by one test evaluation of the validation-selected candidate | Code enforces a participant-disjoint split and shared sample IDs. Requires at least six participants with two valid shared samples each; no experiment was run on real participant data in this audit. |

`IMPLEMENTED` below means the stage exists in code. `VERIFIED` means the indicated automated test passed; it does not mean scientifically validated on a representative biometric study.

## Face images

### `improved_v2` steps

1. OpenCV decodes image bytes as grayscale. Unreadable images are rejected. The shorter image side must be at least 64 pixels, and images over 40 million pixels are rejected.
2. The source image is measured for Laplacian variance (sharpness proxy), mean brightness, standard deviation (contrast proxy), and a high-frequency noise estimate. These measurements produce review warnings; they are not identity scores.
3. A copy used for detection receives CLAHE (clip limit 2.0, 8×8 tiles). Haar frontal-face detection uses scale factor 1.1, 5 neighbors, and a 48×48 minimum box. The largest detected face is selected. Missing, out-of-bounds, too-small, empty, or nearly textureless crops are rejected.
4. A mild bilateral filter (`d=5`, color and spatial sigma 18) is applied only when the estimated noise is high (above 15). It is not applied by default.
5. Eye-pair alignment is attempted with the OpenCV Haar eye cascade. A candidate pair must have plausible separation, vertical location, and angle. If reliable eyes are not found, the unrotated crop is kept. This is a 2D rotation correction, not full pose normalization.
6. Crop is resized to 128×128. CLAHE (clip limit 2.0, 8×8) is applied only if crop contrast is below 42 or brightness is outside 52–205.
7. HOG uses 9 orientations, 8×8 pixels per cell, 2×2 cells per block, and L2-Hys normalization: **8,100 values**. Uniform LBP uses 8 neighbors, radius 1, and a normalized 10-bin histogram: **10 values**. Combined vector: **8,110 values**. These dimensions are checked and all values must be finite.

The profile candidates are `face_hog_v2` (8,100), `face_lbp_v2` (10), and `face_combined_v2` (8,110). `improved_v2` uses the combined descriptor.

### `legacy_v1`

The original compatibility path performs grayscale decode, Haar detection, crop/resize to 128×128, histogram equalization, then the same nominal HOG (8,100) and LBP (10) dimensions. The improved checks and optional alignment are not injected into it, because that could invalidate a saved model's input distribution.

### Limitations

Haar detection can miss profiles, occluded faces, small faces, or varied lighting. Eye detection does not provide robust pose alignment. Quality thresholds are heuristic warnings, not a calibrated acceptance criterion. There is no liveness or presentation-attack detection. Passing image validation does not establish a genuine identity.

## Voice recordings

### `improved_v2` steps and parameters

1. SoundFile decodes to float32, always as a channel matrix. Empty, non-finite, undecodable, or sample rates outside 4–192 kHz are rejected.
2. Clipping ratio is measured on channel samples at absolute amplitude ≥0.999. Channels are averaged to mono; DC mean is subtracted.
3. SciPy polyphase resampling converts audio to 16 kHz. Durations outside 0.8–20 seconds and peak amplitude below 0.008 are rejected. Peak normalization is applied after trimming for descriptor calculation; original peak and DC offset are still reported.
4. Voice activity uses RMS frames of 400 samples (25 ms), 160 sample hop (10 ms), an adaptive energy floor, and a 5-frame majority smoother (50 ms). A fallback relative gate is used when quiet frames are not distinguishable. Less than 0.15 seconds of active frames is rejected. One hundred milliseconds of context is kept around detected activity at the edges. The waveform is not spectrally denoised.
5. A NumPy/SciPy log-mel implementation uses 512-point Hann frames, 160-sample hops, 40 triangular mel filters, log power, and type-II orthonormal DCT. The first 20 coefficients and their first temporal derivatives are summarized over detected active frames by mean and standard deviation.
6. Framewise ZCR and RMS use 512-sample windows and 160-sample hops; mean and standard deviation of each are added.
7. Final vector is **84 values**: MFCC mean/std 40, delta-MFCC mean/std 40, ZCR mean/std 2, RMS mean/std 2. A dimension and finite-value check runs before returning.

Reported quality includes source/target rates, duration, voiced duration, clipped ratio, DC offset, inactive-frame ratio, estimated noise RMS/SNR, and heuristic warnings. The SNR estimate treats the lower-energy frames as a noise-floor proxy; it is not a laboratory acoustic measurement.

The earlier `legacy_v1` vector remains **44 values**: 20 MFCC means, 20 MFCC standard deviations, and scalar mean/std pairs for ZCR and RMS. It retains its original librosa-based calculation for existing artifacts.

### Limitations

Energy VAD can mistake steady noise for speech and may cut quiet phonemes. The SNR calculation and clipping thresholds are quality indicators only. No classical noise reducer was enabled because changing spectral characteristics could change speaker cues. There are no pretrained speaker embeddings or deep-learning components. Voice command recognition is outside this preprocessing extractor.

## Fingerprint images

### `improved_v2` steps

1. OpenCV grayscale decoding; minimum side 96 pixels; maximum 40 million source pixels.
2. Measure original sharpness and contrast, resize to 192×192, then apply CLAHE (clip limit 2.0, 8×8 tiles).
3. Segment the foreground from local standard deviation in 12×12 tiles. Threshold is the larger of 4.0 and the 30th percentile of nontrivial tile variation. Close the coarse mask, upscale using nearest-neighbor, and retain the largest connected component. A foreground ratio below 4% is rejected; a ratio over 96% is warned.
4. Estimate ridge orientation and coherence in 12×12 pixel blocks using a structure tensor over Sobel gradients. In sufficiently coherent foreground blocks, rotate a local patch and use autocorrelation to estimate ridge lag (3–16 pixels); use the median lag when available, otherwise a 10-pixel fallback period.
5. Apply a four-angle Gabor bank at 0°, 45°, 90°, 135°. Kernel is 21×21, sigma 4, aspect ratio 0.5, and wavelength is the estimated period clipped to 5–16 pixels. Take the strongest absolute response and scale its foreground 2nd–98th percentiles to 8-bit.
6. Apply adaptive Gaussian thresholding (21×21, constant −2), orient the binary polarity so ridges are foreground, then 3×3 elliptical opening and closing. Skeletonize with `skimage.morphology.skeletonize`.
7. Crossing number over the 8-neighbor ring identifies ridge endings (crossing number 1) and bifurcations (3). Drop points near the border, outside mask, in coherence below 0.04, and suppress candidates within 8 pixels by retaining higher-coherence points.
8. Build a fixed **53-value** descriptor: 3 Gabor response statistics, 10 LBP histogram values, 6 ridge-frequency histogram values, 8 minutiae-pair distance bins, 8 relative-orientation bins, 3 minutiae-type-pair bins, 8 radial-position bins, and 7 quality/count values. Finite and dimension checks are applied.

The legacy fingerprint feature vector remains **22 values** (mean, standard deviation, and mean absolute response for each of four Gabor orientations plus a 10-bin LBP histogram, as originally implemented). Legacy files keep that old path.

### Matching status and limits

`match_minutiae` provides a rotation/translation-tolerant geometric consensus diagnostic over minutia positions, orientations, and types. It has a small synthetic translation test. It is **not** used as an acceptance decision in trained verification; actual fingerprint verification currently uses the same learned pair-classifier architecture as the other modalities and the 53-value descriptor. No meaningful fingerprint benchmark or identity validation has been run. Segmentation and crossing-number extraction are fragile on low-quality scans, partial prints, and images with scars or dry/wet ridges. Do not describe this as a validated fingerprint matcher.

## Feature vectors and fusion

| Input | `legacy_v1` | `improved_v2` |
|---|---:|---:|
| Face | 8,110 | 8,110 (HOG 8,100 + LBP 10) |
| Voice | 44 | 84 |
| Fingerprint | 22 | 53 |
| Early-fusion descriptor | 8,154 | 8,194 |
| Pair vector (abs difference + elementwise product + cosine) | `2d + 1` (face 16,221; voice 89; fingerprint 45; fusion 16,309) | `2d + 1` (face 16,221; voice 169; fingerprint 107; fusion 16,389) |

Early fusion is feature-level fusion: independently L2-normalize the face vector and voice vector, then concatenate them. It is not score-level averaging. `fusion_rows` pairs face and voice only when both participant ID and capture session ID match. The verification endpoint also requires an enrolled face+voice pair from the same session.

No dataset-fitted mean/variance scaling occurs in image/audio extraction. Pair vectors are scaled by `StandardScaler` inside the fitted SVM/RF pipeline. The model scaler is fitted on training participants' pair rows only. Validation data is only used for threshold/configuration choice. Test participants remain disjoint, and experiment comparison scores only the validation-selected candidate on test.

## Dataset integrity audit

`GET /api/dataset/audit` performs a read-only scan and is available from the Dataset manager's “Run read-only quality and integrity audit” button. It:

- checks stored paths remain under the configured sample directory;
- reports missing/unreadable and corrupt/extraction-failing sample files;
- hashes file contents with SHA-256 and groups byte-identical duplicates;
- recomputes features and checks nonempty finite vectors;
- reports participant-level counts and absent modalities;
- flags face/voice session groups where one modality is absent;
- exposes extractor quality warnings;
- computes robust within-participant, within-modality feature-distance candidates only when there are at least four valid vectors.

Duplicate and outlier findings are review suggestions, never automatic deletion. “Missing modality” means no stored sample of that modality, which may be expected for a study design. The audit does not prove a sample is genuine, correctly labeled, or collected in a consistent environment.

### Local dataset snapshot checked during this task

A read-only SQLite connection and `audit_dataset` were run against the current local data on 2026-11-07. The database contained **4 participants and 12 samples**. The improved extractors reported **0 corrupt/extraction failures**, **0 invalid feature vectors**, and **0 duplicate-content groups**. Modality totals were **10 face, 2 voice, 0 fingerprint**. One face sample was flagged as an outlier review candidate; it was not changed or removed. Four face-only sessions were reported as incomplete for same-session face/voice fusion. Every participant lacked fingerprint samples, and three participants had no voice samples. These are dataset-coverage findings, not verification performance results. No database, sample file, or model artifact was modified.

## Preview API and user interface

`POST /api/preprocess/{face|voice|fingerprint}?profile=improved_v2` accepts multipart field `file`, enforces the existing 12 MB limit, and returns measurements plus actual backend-generated image/waveform outputs. It does not store the submitted file, train a model, or make an authentication decision. Errors in decoding or processing return HTTP 422. On the Verify page, “Preprocessing preview” lets a user select the modality and temporary sample file. Image previews include detected/enhanced face and HOG/LBP maps, or fingerprint input/enhancement/mask/binarization/skeleton/minutiae overlay. Voice previews include the decoded waveform after mono mixing, DC correction, and 16 kHz resampling, the VAD-trimmed waveform, VAD regions and an MFCC coefficient map; ZCR and RMS are shown as plots.

Preview output is explanatory visualization. It must not be interpreted as successful recognition or a confidence score.

## Training and controlled comparisons

`POST /api/experiments/{face|voice|fingerprint|fusion}` compares configured extractor profiles × SVM and Random Forest. Rows are matched by original sample ID, so all candidate configurations use the common set of valid source files. At least six common participants and two samples per participant are required. The deterministic participant split assigns disjoint training, validation, and test cohorts. The scaler/model are fit on training pairs; validation selects threshold and candidate using minimum validation HTER, then lower FAR, then deterministic profile/algorithm tie breaks. Only the selected candidate is tested. Test participants are not used to select preprocessing or threshold.

This endpoint persists the selected model and evaluation report when successful. Do not run it against the real dataset casually if preserving existing model files is required: successful runs replace the selected `{modality}_{algorithm}.joblib` and report. It was not invoked as part of this audit; existing artifacts and participant records were left untouched.

## Visual examples

No real user biometric sample was copied into this document. Automated tests use generated synthetic WAV data, a generated sinusoidal ridge-like fingerprint, and an artificial binary skeleton; these are code tests, not before/after evidence on real samples. Use the preview endpoint on a consented sample to see actual processing output.

## Tests added and run

New tests in `backend/tests/test_preprocessing_audit.py` cover:

- corrupt voice/fingerprint inputs and undersized face/fingerprint images;
- silence rejection and finite 84-value voice extraction on synthetic audio;
- 53-value finite fingerprint extraction on synthetic ridge-like pixels;
- face HOG/LBP/combined dimensions and finite outputs;
- crossing-number ending/bifurcation detection;
- rigid translation minutiae consensus;
- deterministic repeat extraction, model-artifact profile routing, and improved early-fusion dimensions;
- duplicate bytes, corrupt files, missing modality/session warnings, path containment, and read-only audit behavior.

The full backend suite was run with Python 3.13.3: `30 passed`. Existing split, threshold calibration, and metric/EER unit tests also pass as part of that suite. The frontend production build passed (`tsc -b` and Vite build). No model training, real participant evaluation, threshold re-selection, or test-cohort scoring was run during this preprocessing upgrade, and no real biometric accuracy claim is made.

### Still unverified / missing

- Representative quality/feature stability experiments across lighting, camera, microphones, noise, languages, fingerprint sensors, and demographic groups.
- Validation evidence that optional bilateral filtering or CLAHE improves generalization; these are conditional heuristics, not a proven enhancement.
- Robust face pose alignment and face liveness detection.
- General speech/noise separation or validated VAD.
- Fingerprint minutiae matcher validation and use as the acceptance path.
- Real-data controlled preprocessing comparisons: current data audit found four participants (six required) and no fingerprint samples, so profile comparison cannot currently run on the local cohort. Same-session fusion coverage is also incomplete.
- Cross-session and participant-disjoint scientific evaluation on a sufficiently large consented cohort.

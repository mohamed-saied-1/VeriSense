# ORL face dataset read-only dry-run audit

**Audit date:** 2026-11-07  **Workspace:** `C:\Users\moham\Downloads\VeriSense`  **Dataset:** `C:\Users\moham\Downloads\VeriSense\datasets\face\ORL`  **Status:** completed without training

## Executive summary

Inspected the requested ORL tree: **40 participant directories**, **400 PGM files**, with **340 successful improved_v2 extractions** and **60 extraction failures**. This audit ran the repository extractor in memory only. No database import, model fitting, or artifact write was performed.

- Expected folders `s1` through `s40`: PASS; missing: none, unexpected: none.
- Expected 10 numbered images per identity: PASS; total discovered: 400.
- Readable PGM: 400/400; exact duplicate SHA-256 groups: 0.
- Successful vectors with exactly 8,110 finite values: 340/400; dimension/finite failures among successes: 0.
- Haar returned no boxes for 60 images; multiple boxes for 0 images. No multiple-box duplicates were observed; semantic false positives require manual box labels and are not automatically counted.
- Preprocessing montage: [`ORL_PREPROCESSING_MONTAGE.png`](ORL_PREPROCESSING_MONTAGE.png), containing six extraction failures and six successful examples. Full per-image data and SHA-256: [`ORL_SAMPLE_MANIFEST.csv`](ORL_SAMPLE_MANIFEST.csv).

## Dataset integrity

The folder scan found 40 directories and 400 `.pgm` files. Per-participant PGM counts range 10 to 10; participants with counts other than ten: none. Expected exact filenames `1.pgm` through `10.pgm` mismatches: 0.

OpenCV decoded 400 files. Unreadable/corrupt files: none. Exact byte duplicate groups: none.

### Dimensions and grayscale pixel ranges

Dimensions: {(92, 112): 400}. Pixel value range across readable images: 0 to 251 (8-bit grayscale expected range 0 to 255). Mean image-level brightness: {'min': 76.83559782608695, 'p10': 95.0947399068323, 'median': 113.0662849378882, 'p90': 130.1323951863354, 'max': 147.98893633540374, 'mean': 112.6312849378882}; image-level pixel standard deviation: {'min': 32.387234057363116, 'p10': 37.64251205977537, 'median': 47.187680052076836, 'p90': 57.17000291864462, 'max': 64.25184582916633, 'mean': 47.436664562904774}.

## Extractor and detection results

Each file was passed to `app.features.face_features(raw_bytes)`, which calls the actual `improved_v2` implementation: input validation, lighting-adaptive detector CLAHE, Haar Cascade (scaleFactor 1.1, minNeighbors 5, minSize 48x48), largest-area box selection, quality checks, conditional processing/alignment, resize to 128x128, HOG and LBP. Extractor failures are recorded with exception text in the manifest.

- Improved_v2 extraction success: **340/400 (85.00%)**.
- Extractor failures: **60 (15.00%)**; grouped reasons: {'ValueError: No face was detected. Use a clear, front-facing image.': 60}.
- Detector returned at least one box: **340/400**. Zero-box samples: ['s1_2', 's1_4', 's1_5', 's1_6', 's2_1', 's2_5', 's3_5', 's4_10', 's5_1', 's5_4', 's5_5', 's5_6', 's5_7', 's10_9', 's13_3', 's15_4', 's16_6', 's16_7', 's16_8', 's17_7', 's17_10', 's19_1', 's19_2', 's19_10', 's22_4', 's25_2', 's25_4', 's25_5', 's25_8', 's26_4', 's26_5', 's26_10', 's28_9', 's28_10', 's29_9', 's30_4', 's30_5', 's31_5', 's31_10', 's32_7', 's34_1', 's34_2', 's34_3', 's34_4', 's34_5', 's34_6', 's34_7', 's34_8', 's34_10', 's35_2', 's35_3', 's35_5', 's35_9', 's36_7', 's39_3', 's39_6', 's39_7', 's39_8', 's39_10', 's40_4'].
- Multiple-box detections: **0/400** (one box for 340 images, zero for 60). The single-box semantic false-positive count is not established without per-image ground-truth boxes.
- Selected crop width/height statistics: width {'min': 60.0, 'p10': 72.0, 'median': 77.0, 'p90': 83.0, 'max': 87.0, 'mean': 77.0}; height {'min': 60.0, 'p10': 72.0, 'median': 77.0, 'p90': 83.0, 'max': 87.0, 'mean': 77.0}. Source/crop values are recorded per sample.
- All successful features finite and 8,110-dimensional: **True**. HOG contributes 8,100 and uniform LBP 10. Descriptor L2 norm range: 15.0046 to 15.0090.

### Quality measurements

For successfully extracted images, quality ranges and quantiles are (min, p10, median, p90, max, mean):

- Brightness mean: `{'min': 76.84, 'p10': 95.559, 'median': 112.73, 'p90': 130.049, 'max': 143.38, 'mean': 112.59405882352942}`
- Contrast standard deviation: `{'min': 32.39, 'p10': 38.205999999999996, 'median': 48.05, 'p90': 57.972, 'max': 64.25, 'mean': 48.02647058823529}`
- Laplacian blur proxy: `{'min': 221.759, 'p10': 469.5353, 'median': 874.848, 'p90': 1987.8693000000007, 'max': 3744.023, 'mean': 1087.6198294117646}`
- Estimated noise sigma: `{'min': 1.48, 'p10': 2.97, 'median': 2.97, 'p90': 4.45, 'max': 5.93, 'mean': 3.5967352941176474}`
- Extractor warning counts: `{}`

These are heuristic image-quality indicators, not identity-quality scores or evidence of recognition accuracy. ORL imagery is 92x112; the pipeline upscales detected crops to 128x128, so descriptor dimensions remain fixed but interpolation cannot recover absent detail.

### Detection interpretation

The full box coordinates and selected largest-area box for each sample are in the CSV manifest. A diagnostic montage shows all boxes (selected box in blue, others in muted red) and the final 128x128 descriptor input. No image produced multiple boxes. Therefore multi-box/duplicate detections: 0. The 60 detector misses are false negatives relative to this face-only dataset. The 340 single boxes are not automatically certified as true face boxes; six representative successes were visually reviewed in the montage and appear to cover the face, but the other 334 were not independently box-labeled. Confirmed semantic false-positive count is therefore not established by this dry run.

## Participant split and gallery allocation

The exact application `split_participants` implementation was applied to IDs `s1` through `s40` (seed 42). This validates the deterministic identity split given the expected ID list; it does not assert that source images were enrolled/imported.

- Training (24): `s39, s16, s9, s26, s13, s7, s24, s14, s32, s35, s29, s28, s5, s31, s19, s34, s38, s37, s33, s15, s36, s2, s30, s18`
- Validation (8): `s6, s3, s27, s12, s1, s23, s25, s40`
- Final testing (8): `s20, s22, s8, s11, s4, s10, s21, s17`
- Identity overlap: 0.

Gallery allocation plan uses seed 2026 and the same reference/probe assignment rule documented in the previous blocked report: order files by numeric filename, shuffle once across validation then test IDs, first five references and remaining five probes. Each genuine probe is excluded by sample ID from its own gallery. Before removing extractor failures, each validation/test cohort has 40 planned genuine probes (5 per identity) and, if all other seven claimed identities are tested, 280 planned impostor claim trials. These are upper-bound planned counts, not scored trials. The random 5-reference/5-probe assignment includes failed extracts: validation valid-reference/valid-probe counts by ID are `s6 5/5, s3 4/5, s27 5/5, s12 5/5, s1 4/2, s23 5/5, s25 2/4, s40 4/5`; test counts are `s20 5/5, s22 5/4, s8 5/5, s11 5/5, s4 4/5, s10 5/4, s21 5/5, s17 4/4`. Thus the exact requirement of five valid references and five valid probes is not met for three validation identities and four test identities under this fixed assignment. Across the validation/test cohorts, only four identities each have all five valid references and all five valid probes. Since all ten images must extract successfully to satisfy a 5+5 allocation, alternate random assignment cannot repair identities with fewer than ten successful images. No classifier scores or threshold evaluation were produced.

### Validation reference/probe assignment

- `s6` refs: 2.pgm, 10.pgm, 1.pgm, 7.pgm, 9.pgm; probes: 4.pgm, 6.pgm, 3.pgm, 8.pgm, 5.pgm
- `s3` refs: 4.pgm, 1.pgm, 5.pgm, 10.pgm, 2.pgm; probes: 6.pgm, 3.pgm, 7.pgm, 8.pgm, 9.pgm
- `s27` refs: 7.pgm, 6.pgm, 3.pgm, 8.pgm, 10.pgm; probes: 2.pgm, 4.pgm, 1.pgm, 5.pgm, 9.pgm
- `s12` refs: 4.pgm, 9.pgm, 5.pgm, 10.pgm, 1.pgm; probes: 2.pgm, 3.pgm, 6.pgm, 8.pgm, 7.pgm
- `s1` refs: 5.pgm, 7.pgm, 8.pgm, 9.pgm, 3.pgm; probes: 1.pgm, 6.pgm, 4.pgm, 10.pgm, 2.pgm
- `s23` refs: 3.pgm, 6.pgm, 10.pgm, 1.pgm, 8.pgm; probes: 9.pgm, 4.pgm, 5.pgm, 2.pgm, 7.pgm
- `s25` refs: 3.pgm, 9.pgm, 5.pgm, 8.pgm, 4.pgm; probes: 2.pgm, 10.pgm, 1.pgm, 7.pgm, 6.pgm
- `s40` refs: 4.pgm, 2.pgm, 9.pgm, 7.pgm, 10.pgm; probes: 8.pgm, 1.pgm, 5.pgm, 3.pgm, 6.pgm

### Extractable sample availability in the proposed split

Training IDs have these valid descriptor counts: `s39:5, s16:7, s9:10, s26:7, s13:9, s7:10, s24:10, s14:10, s32:9, s35:6, s29:9, s28:8, s5:5, s31:8, s19:7, s34:1, s38:10, s37:10, s33:10, s15:9, s36:9, s2:8, s30:8, s18:10`. Consequently, the actual available training pairs from successful ORL extractions are 750 genuine and 18,165 impostor rows, and `s34` contributes no genuine pair. This is a significant class imbalance and a data-quality blocker, not a reason to fabricate or duplicate vectors.

### Final-test reference/probe assignment

- `s20` refs: 4.pgm, 10.pgm, 8.pgm, 7.pgm, 6.pgm; probes: 1.pgm, 2.pgm, 9.pgm, 3.pgm, 5.pgm
- `s22` refs: 1.pgm, 9.pgm, 5.pgm, 2.pgm, 8.pgm; probes: 3.pgm, 4.pgm, 10.pgm, 6.pgm, 7.pgm
- `s8` refs: 8.pgm, 3.pgm, 5.pgm, 6.pgm, 9.pgm; probes: 4.pgm, 2.pgm, 7.pgm, 1.pgm, 10.pgm
- `s11` refs: 3.pgm, 6.pgm, 2.pgm, 10.pgm, 1.pgm; probes: 9.pgm, 7.pgm, 4.pgm, 8.pgm, 5.pgm
- `s4` refs: 6.pgm, 3.pgm, 10.pgm, 5.pgm, 9.pgm; probes: 7.pgm, 4.pgm, 8.pgm, 2.pgm, 1.pgm
- `s10` refs: 2.pgm, 5.pgm, 3.pgm, 1.pgm, 7.pgm; probes: 10.pgm, 4.pgm, 9.pgm, 6.pgm, 8.pgm
- `s21` refs: 3.pgm, 1.pgm, 2.pgm, 4.pgm, 10.pgm; probes: 5.pgm, 9.pgm, 7.pgm, 6.pgm, 8.pgm
- `s17` refs: 3.pgm, 1.pgm, 6.pgm, 10.pgm, 5.pgm; probes: 9.pgm, 4.pgm, 8.pgm, 2.pgm, 7.pgm

## Pair-count and memory estimate

Idealized with all 10 images for each of 24 training identities and 16,221 pair features: 1,080 genuine pairs plus 27,600 impostor pairs (28,680 rows). Actual successful extraction counts in the proposed training cohort yield 750 genuine and 18,165 impostor pairs (18,915 rows); participant s34 has only one valid vector and contributes no genuine pair. A balanced downsample would contain 1,500 rows from actual successes (2,160 idealized). Float32 matrix storage is about 1.227 GB for all actual rows or 0.097 GB balanced; float64 copies are about 2.454 GB or 0.195 GB. Dense RBF kernel estimates are about 2.861 GB actual or 0.018 GB balanced. These estimates exclude Python/list overhead, model memory, copies and temporary arrays.

For the actual successful training samples, float32 pair matrix storage is approximately 1.227 GB and the dense RBF kernel approximately 2.861 GB (plus transient/estimator overhead). The current `_make_pairs` constructs all impostor pairs and does not downsample; `class_weight='balanced'` changes classifier weighting, not pair matrix size. Training is deliberately not run in this audit. A production training implementation should estimate peak memory and consider deterministic balanced sampling or chunked construction while keeping source samples and participant partitions intact.

## Production-data and artifact preservation

This audit read files directly from the dataset directory and called feature extraction in memory. It did not open the SQLite database, upload/import samples, invoke APIs, train models, or write under `data/`. Pre/post SHA-256 values:

| File | Before SHA-256 | After SHA-256 | Result |
|---|---|---|---|
| `data/verisense.sqlite3` | `38263d0ec76bd6ad88ea5563685c9d533e753835fbf5ba0cca8e4652b96d287f` | `38263d0ec76bd6ad88ea5563685c9d533e753835fbf5ba0cca8e4652b96d287f` | unchanged |
| `data/models/face_svm.joblib` | `fa17271c9c2a169de334c02351ceaa1d3fe1a58c969d0c8ae617aa2466f464f7` | `fa17271c9c2a169de334c02351ceaa1d3fe1a58c969d0c8ae617aa2466f464f7` | unchanged |
| `data/models/face_random_forest.joblib` | `1bc6d24e8e99b2558f21f32ea9344bb9cdfc6364920668c5a7221949ca24ee8d` | `1bc6d24e8e99b2558f21f32ea9344bb9cdfc6364920668c5a7221949ca24ee8d` | unchanged |

The same exact SHA-256 values were observed immediately before and after this audit.

## Readiness and required fixes before training

**Can the ORL files be processed by the current improved_v2 extractor?** Yes for all files that extracted successfully; observed success rate is 85.00%. This only establishes operational compatibility for this corpus, not biometric accuracy or scientific suitability.

Before training: (1) resolve or exclude the 60 detector misses using a validated, consistent preprocessing policy; the current random 5+5 gallery plan is not feasible for all validation/test identities after extraction failures; (2) review the failed and low-quality cases in the montage and manifest; (2) manually validate any chosen crop detector policy, because Haar can miss or return extra windows; (3) confirm consent/license and dataset provenance for the intended academic use; (4) freeze the seed, exact sample assignments and preprocessing version; (5) ensure evaluation uses the new `gallery_mean_v1` gallery semantics and excludes each genuine probe from references; (6) prevent test-cohort tuning and persist a sample hash manifest; and (7) estimate peak memory for the actual pair-building implementation. The classic ORL set has 40 identities and modest controlled variation, so one 24/8/8 split remains a small benchmark and should not support deployment claims.

## Audit boundaries

No SVM/Random Forest fitting, threshold calibration, validation scoring, final-test scoring, database import, or model artifact modification occurred. The image-level audit statistics describe only these files and this preprocessing implementation; they are not verification performance metrics.

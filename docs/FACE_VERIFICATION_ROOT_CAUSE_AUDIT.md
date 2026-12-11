# VeriSense face verification root-cause audit

**Audit date:** 2026-11-07
**Scope:** Read-only inspection of the face dataset, preprocessing, saved SVM and Random Forest artifacts, pair construction, score/threshold behavior, and offline verification probes.
**Data handling:** No source code, threshold, model, database row, sample file, or verification-attempt record was modified. No training or application verification endpoint was invoked. The only generated files are this report and [`FACE_PREPROCESSING_DIAGNOSTIC.png`](FACE_PREPROCESSING_DIAGNOSTIC.png), an offline visualization of an existing enrolled sample.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Evidence and current results](#2-evidence-and-current-results)
3. [Dataset analysis](#3-dataset-analysis)
4. [Detection and preprocessing](#4-detection-and-preprocessing)
5. [Feature extraction](#5-feature-extraction)
6. [Training data and pair generation](#6-training-data-and-pair-generation)
7. [SVM diagnosis](#7-svm-diagnosis)
8. [Random Forest diagnosis](#8-random-forest-diagnosis)
9. [Threshold and score calibration](#9-threshold-and-score-calibration)
10. [Reference aggregation](#10-reference-aggregation)
11. [Controlled verification tests](#11-controlled-verification-tests)
12. [Comparative experiment design](#12-comparative-experiment-design)
13. [Recommended architecture and prioritized fixes](#13-recommended-architecture-and-prioritized-fixes)
14. [Additional data requirements](#14-additional-data-requirements)

## 1. Executive summary

**The current face models are not reliable identity verifiers.** The strongest confirmed cause is that each model is fitted on only six pair rows from four face images belonging to just two people, while each row has 16,221 values. The two classifiers fit all six training rows perfectly, but this provides no evidence of generalization.

The saved SVM has collapsed on unseen comparisons: all 36 validation and all 21 test comparisons receive the identical score `0.42748066165192905`, regardless of label or image. Its frozen threshold is `0.4274806616519291`, one representable floating-point step above that score, so it rejects every validation and test comparison—including a probe byte-identical to an enrolled reference. This is **CONFIRMED** by re-extracting current samples and scoring the saved model offline.

The Random Forest separates some held-out trials, but it memorizes its six training examples and is poorly supported by the validation cohort. Its stored test set has only 21 correlated pair trials from two held-out people. It accepts a current sample from participant `2` while claiming participant `111` at the saved threshold. Its reported 61.90% accuracy and 63.18% AUC do not establish useful security performance.

The reported two detections on the example image are reproducible. The detector returns two disjoint boxes: an 84×84 non-face region and a 256×256 box around the person. The largest-box rule chooses the actual face. This confirms a false-positive detection, but the selected crop in this example is correct. Other images also have multiple detections, so the detector output must not be treated as a count of people.

The data has 20 face images from six participants, no byte-identical duplicates, and no near-duplicate candidates under the audited perceptual-hash/SSIM screening. This is not enough identity diversity for robust training, validation, and testing. Most participants were captured in a single session; participant `111` has three sessions, but the other five participants do not provide cross-session evidence.

### Finding classification

| Finding | Classification | Evidence |
|---|---|---|
| Training has only 2 identities, 4 source images, and 6 pair rows for 16,221-dimensional rows. | **CONFIRMED** | Saved participant split; `_make_pairs` in `backend/app/verification.py`; recomputed counts below. |
| SVM produces one identical score for every validation/test pair and rejects all. | **CONFIRMED** | Recomputed from the saved artifact and all current face samples. |
| The SVM threshold is one ULP above its tied score. | **CONFIRMED** | Threshold and score values below; implementation uses `scores >= threshold`. |
| Forest fits all six training rows perfectly but accepts at least one held-out impostor at its current threshold. | **CONFIRMED** | Recomputed predictions and controlled impostor probe. |
| 48.87-brightness image reports a non-overlapping false Haar box. | **CONFIRMED** | Offline detection and diagnostic image. |
| Max-score gallery inference can increase false accepts, and the stored pair threshold is not calibrated for that inference rule. | **CONFIRMED** | `main.py` uses `max`; pairwise training/threshold code and validation-only aggregation probe. |
| Lighting and crop variation cause identity-score errors in general. | **LIKELY** | Source samples vary substantially, but this cohort cannot isolate causal effects. |
| Moderate-pose recognition performance. | **NOT TESTABLE** | No pose labels or controlled pose capture protocol are present. |
| Population-level biometric accuracy or security suitability. | **NOT VERIFIED** | Six people and 21 test pairs are inadequate for this claim. |

## 2. Evidence and current results

### Inspected files and saved artifacts

- Face extraction and quality reporting: `backend/app/features.py`, especially `_face_stages`, `_face_descriptor`, `face_features`, and `extract_features`.
- Pair construction, splitting, fitting, score direction, threshold selection, and saved evaluation: `backend/app/verification.py` (`pair`, `split_participants`, `_make_pairs`, `_positive_scores`, `_select_threshold`, `train`).
- Inference and gallery aggregation: `backend/app/main.py`, `verify` endpoint.
- Read-only database: `data/verisense.sqlite3`.
- Saved models: `data/models/face_svm.joblib`, `data/models/face_random_forest.joblib`.
- Stored reports: `data/reports/face_svm_evaluation.json` and `data/reports/face_random_forest_evaluation.json`.

Both artifacts specify `improved_v2`, use the 8,110-value combined face descriptor, and contain the split `train=[4,3]`, `validation=[6,5]`, `test=[2,111]`. Their scaler expects 16,221 pair values. The evaluation report sidecars agree with the saved results at the time inspected.

The read-only snapshot hashes were database `38263d0ec76bd6ad88ea5563685c9d533e753835fbf5ba0cca8e4652b96d287f`, SVM artifact `fa17271c9c2a169de334c02351ceaa1d3fe1a58c969d0c8ae617aa2466f464f7`, and Random Forest artifact `1bc6d24e8e99b2558f21f32ea9344bb9cdfc6364920668c5a7221949ca24ee8d`. At snapshot, the database last-write time was 2026-11-07 13:13:28 UTC and model last-write times were 13:07:01 UTC (SVM) and 13:07:09 UTC (forest). These identify the inspected files; they do not provide model-to-training-sample provenance.

### Saved held-out results

| Model | Threshold | Test pairs (genuine / impostor) | TP | TN | FP | FN | Accuracy | ROC-AUC | FAR | FRR | EER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SVM | 0.4274806616519291 | 21 (11 / 10) | 0 | 10 | 0 | 11 | 47.62% | 50.00% | 0.00% | 100.00% | 50.00% |
| Random Forest | 0.425 | 21 (11 / 10) | 6 | 7 | 3 | 5 | 61.90% | 63.18% | 30.00% | 45.45% | 41.86% |

The test observations are **pair trials, not independent people**. The split holds out two participants, and pair construction reuses their samples across many trials. These metrics are exploratory only.

### Read-only checks performed

The saved pipelines were loaded without fitting or writing. The current face files were read, SHA-256 hashed, and re-extracted using the same `improved_v2` extractor. Pair scores and split predictions were recomputed in memory. The example sample visualization was generated directly from its file. No API call was used, so no verification-attempt row was written.

## 3. Dataset analysis

The active database has 20 face sample rows across six participant IDs. All 20 referenced files existed, decoded, and produced finite 8,110-value vectors. No exact SHA-256 duplicate pair was found. Near-duplicate screening used 128×128 grayscale perceptual hashes (DCT hash, 64 bits; review threshold Hamming distance ≤12) and SSIM (review threshold ≥0.85); no candidate pair was flagged. These thresholds are a screening heuristic, not a proof that images are independent.

### Participant-by-sample inventory

The sample ID is shown by its unique first eight characters. Image dimensions are source width × height. `Boxes` is the Haar detection count; `Crop` is the selected crop width × height. Session IDs are shortened to eight characters; samples sharing a session prefix were stored in the same recorded capture session.

| Participant | Sample ID prefix | Session prefix | Source size | Boxes | Selected crop | Brightness | Laplacian variance |
|---|---|---|---:|---:|---:|---:|---:|
| 111 | `861f6254` | `779211ed` | 680×593 | 1 | 234×234 | 169.21 | 112.843 |
| 111 | `5feace00` | `1d6f1768` | 3024×4032 | 6 | 764×764 | 139.94 | 207.989 |
| 111 | `69a19f73` | `1d6f1768` | 3024×4032 | 3 | 397×397 | 162.99 | 123.122 |
| 111 | `c898966c` | `1d6f1768` | 3024×4032 | 1 | 681×681 | 133.94 | 142.013 |
| 111 | `557f04f5` | `6ee4451d` | 941×1671 | 2 | 256×256 | 48.87 | 372.911 |
| 2 | `4aff2520` | `c5c529a7` | 250×375 | 1 | 100×100 | 125.90 | 5911.843 |
| 2 | `105759f5` | `c5c529a7` | 399×501 | 1 | 138×138 | 125.32 | 1961.960 |
| 3 | `fa4dbe75` | `81908d37` | 236×354 | 1 | 146×146 | 34.43 | 400.291 |
| 3 | `839e9702` | `81908d37` | 303×400 | 1 | 181×181 | 173.05 | 841.993 |
| 4 | `144ad587` | `d8bc74c1` | 1200×688 | 1 | 372×372 | 63.36 | 79.949 |
| 4 | `cde389d4` | `d8bc74c1` | 495×619 | 1 | 204×204 | 64.62 | 1036.195 |
| 5 | `649abe34` | `7e324a2e` | 960×1439 | 1 | 416×416 | 139.30 | 1116.739 |
| 5 | `8aa108f0` | `7e324a2e` | 679×452 | 2 | 212×212 | 89.61 | 214.025 |
| 5 | `f31ede48` | `7e324a2e` | 399×501 | 1 | 79×79 | 114.99 | 1199.754 |
| 5 | `991439f9` | `7e324a2e` | 300×390 | 1 | 242×242 | 128.12 | 1258.427 |
| 5 | `647aeb5e` | `7e324a2e` | 1364×2425 | 2 | 643×643 | 83.37 | 82.849 |
| 6 | `35e2d48a` | `0fd957e7` | 300×390 | 1 | 253×253 | 111.34 | 552.351 |
| 6 | `9f372317` | `0fd957e7` | 447×447 | 1 | 93×93 | 206.75 | 532.350 |
| 6 | `456d1c9d` | `0fd957e7` | 565×353 | 2 | 76×76 | 42.62 | 228.356 |
| 6 | `5c1b6b57` | `0fd957e7` | 399×501 | 2 | 97×97 | 128.73 | 455.833 |

Brightness spans 34.43–206.75. Blur proxy values span 79.949–5911.843. All samples passed the current low-sharpness warning threshold (`Laplacian variance <20`), but that threshold is a heuristic and the metric changes with resolution and image content. This does not certify that all captures are suitable for identity recognition. Several crops are small (76–100 pixels before normalization); the pipeline upsizes them to 128×128.

Participant `111` has three sessions, with three images clustered in session `1d6f1768`; participants `2`–`6` each have only one recorded session. Participant `111` therefore supplies the only cross-session genuine trials in the current corpus. There are 22 same-session genuine image pairs, 7 cross-session genuine pairs, and 161 impostor image pairs if all possible image pairs are enumerated. Repeated frames or correlated source images can make pair trials dependent even when file hashes differ.

**Dataset sufficiency: CONFIRMED INSUFFICIENT for a reliable learned verification model.** Six identities are not enough to establish identity generalization, and only two identities are available to fit each classifier. A participant-disjoint protocol is present, but the number of identities in each cohort is too small for stable model and threshold selection.

## 4. Detection and preprocessing

### Implemented `improved_v2` face pipeline

In `backend/app/features.py::_face_stages`:

1. Decode image bytes as color, convert to grayscale, reject undecodable images, a shortest side below 64 pixels, or more than 40 million source pixels.
2. Measure source brightness, contrast, Laplacian variance, and a high-frequency noise proxy.
3. Apply CLAHE to the detector input when contrast is below 42, brightness below 52, or brightness above 205.
4. Run OpenCV's frontal-face Haar Cascade with `scaleFactor=1.1`, `minNeighbors=5`, `minSize=(48,48)`.
5. Select the largest-area returned box. There is no detector confidence score, person-level non-maximum suppression, or learned face validation.
6. Optionally apply bilateral filtering only when the noise estimate exceeds 15. No current enrolled image reached that level, so the filter was not applied to these 20 samples.
7. Attempt eye detection and rotate the crop by the estimated eye-line angle if a plausible eye pair is found. This corrects only in-plane rotation; it is not pose normalization. It was applied on most samples, with some eye-pair failures and angles ranging up to about 5.79° in magnitude.
8. Resize to 128×128 and apply crop CLAHE under the same brightness/contrast conditions.
9. Extract HOG and uniform LBP.

### The reported two detections

For sample `557f04f5-0765-46ff-819f-5a96b49d8842`, offline re-extraction reported brightness 48.87, blur proxy 372.911, and two detections. The boxes were `[198,306,84,84]` and `[353,566,256,256]` in `(x,y,width,height)` order. Their intersection-over-union is zero. Visual inspection shows the small box is over a non-face background region; the larger box covers the person. The largest-area rule selects the 256×256 face crop. Thus:

- **A false positive exists:** CONFIRMED.
- **The selected crop is the wrong one in this image:** NOT CONFIRMED; the selected large crop is the person's face.
- **The count means two people were found:** FALSE; Haar can return non-face windows.

The diagnostic visualization shows the original with both boxes, selected crop, final 128×128 descriptor input, HOG visualization, and LBP codes: [`FACE_PREPROCESSING_DIAGNOSTIC.png`](FACE_PREPROCESSING_DIAGNOSTIC.png).

Seven of the 20 enrolled images returned more than one box. The detector's largest-box heuristic resolved the target image, but multiple detection counts and the sample-level results show that detections need review/validation rather than being interpreted as face counts. A Haar face detection is not identity recognition or liveness detection.

## 5. Feature extraction

### Dimensions and observed values

HOG is 8,100 dimensions from 9 orientations, 8×8-pixel cells, 2×2-cell blocks, and L2-Hys normalization. Uniform LBP is an 8-neighbor, radius-1, normalized 10-bin histogram. Concatenation yields 8,110 values. Pair construction creates `abs(a-b)` (8,110), `a*b` (8,110), and cosine similarity (1), totaling 16,221.

Across the 20 current sample descriptors:

| Measurement | HOG block | LBP block |
|---|---:|---:|
| Shape | 20×8,100 | 20×10 |
| Per-vector L2 norm range | 14.967–15.000 | 0.331–0.496 |
| Element mean | 0.1231 | 0.1000 |
| Element standard deviation | 0.1123 | 0.0736 |

HOG accounts for about 99.9315% of the combined descriptor's raw squared magnitude. This is a **raw-vector energy observation**, not proof that the classifier ignores LBP: each pair column is subsequently standardized by the saved `StandardScaler`, so the raw block magnitude does not directly carry through as a single common scale. LBP still has only ten bins and may be less expressive than the HOG block.

No sample-feature column was constant or near-constant under the audited raw-vector variance cutoffs (≤1e-12 and <1e-8). In contrast, the pair-training scaler has 69 exactly constant and 168 near-constant columns. This is expected with six rows and sparse/correlated pair features; it is not evidence that 16,221 independent pieces of training information exist.

Cosine similarity between raw face descriptors:

| Pair type | Count | Mean | Range |
|---|---:|---:|---:|
| Same participant, same session | 22 | 0.693 | 0.510–0.857 |
| Same participant, different session | 7 | 0.817 | 0.723–0.889 |
| Different participants | 161 | 0.670 | 0.517–0.791 |

The same-session versus impostor distributions overlap substantially. The apparently higher cross-session mean comes from only seven pairs for participant `111`; it cannot support a claim that cross-session comparisons are easier. This small-sample pattern is a warning about source/capture variation and cohort composition, not a general biometric result.

Normalization is consistent at extraction time: the same profile produces finite 8,110-value vectors for enrollment and probe. Pair features are scaled by the saved pipeline's `StandardScaler`; it was fitted on only six training pair rows. There is no evidence of validation/test scaler fitting in the inspected training code.

## 6. Training data and pair generation

### Pair logic and split

`split_participants` deterministically shuffles participant IDs with seed 42 and creates disjoint training, validation, and test cohorts. The saved split is train `[4,3]`, validation `[6,5]`, test `[2,111]`; no participant ID crosses a split. Pair generation in `_make_pairs` creates genuine pairs only from two distinct samples of one participant and impostor pairs from samples belonging to different participants. This logic is correct for its stated pair labels.

| Cohort | Participants | Samples per participant | Genuine pairs | Impostor pairs | Total pair rows |
|---|---|---|---:|---:|---:|
| Training | 3, 4 | 2, 2 | 2 | 4 | 6 |
| Validation | 5, 6 | 5, 4 | 16 | 20 | 36 |
| Test | 2, 111 | 2, 5 | 11 | 10 | 21 |

There is no source-sample overlap between identity cohorts. Within each cohort, however, each source image appears in multiple pair rows. These rows are correlated; pair counts overstate the number of independent observations. For example, all six training rows are formed from only four images. The test set uses only two identities and 7 source images, even though it has 21 rows.

### Statistical consequence

The classifier sees six observations in 16,221 dimensions: roughly 2,704 pair features per training row. The centered training matrix rank can be no greater than five. A scaler cannot create information or make the rows independent. Six examples cannot estimate a useful boundary with this many degrees of freedom, and the SVM/RF perfect training accuracy is consistent with memorization.

Class balance is 2 genuine to 4 impostor training rows; the classifiers use `class_weight="balanced"`. This addresses the nominal class count only; it does not address dependence or identity diversity. No augmentation or synthetic new identity examples were used.

## 7. SVM diagnosis

The saved SVM pipeline is `StandardScaler` followed by an RBF `SVC` with `C=1.0`, `gamma="scale"`, class-balanced weights, `probability=False`, and `random_state=42`. The saved classifier has six support vectors (`n_support_=[4,2]`), meaning every training row is a support vector.

| Cohort | Labels | Unique score count | Score range | Accuracy at frozen threshold | Positive decisions |
|---|---:|---:|---:|---:|---:|
| Train | 2 genuine / 4 impostor | 6 | 0.2741–0.7259 | 100% | 2 |
| Validation | 16 / 20 | **1** | **0.42748066165192905 only** | 55.56% | 0 |
| Test | 11 / 10 | **1** | **0.42748066165192905 only** | 47.62% | 0 |

The raw SVC decision function is exactly `-0.29213746218010783` for every validation and test row. `_positive_scores` applies a sigmoid (`expit`) to this decision value, which is monotone and preserves the intended direction: larger values mean stronger genuine-class evidence. It is **not a calibrated probability**.

The behavior is confirmed on arbitrary probes from the current gallery: the same tied score appears for a genuine different-sample comparison, a cross-participant comparison, and an exact same-file comparison. This is a collapsed out-of-cohort model response, not a useful confidence estimate. The cause is **LIKELY** the tiny, high-dimensional, highly dependent training set and unsupported extrapolation to unseen identities; the audit does not claim a single internal SVC defect as the sole cause.

## 8. Random Forest diagnosis

The saved forest is 200 trees with balanced class weights and random seed 42, behind a `StandardScaler`. Other estimator settings are scikit-learn defaults. It also gets all six training rows correct (100% training accuracy). Its training scores are `[0.735, 0.710, 0.110, 0.175, 0.135, 0.145]`, a clear fit to the tiny pair training set, not evidence of robust recognition.

Validation has 36 correlated trials with 18 unique scores, ranging 0.345–0.455. At the stored threshold 0.425, validation accuracy is 61.11%, with FAR 20% and FRR 62.5%. Test has 12 unique scores from 0.375–0.460 and standard deviation 0.0227; at threshold 0.425 it yields 3 false accepts and 5 false rejects.

The forest can accept impostors because its score distributions overlap and the selected threshold is trained from only two validation identities. A maximum over multiple references further increases the chance that one impostor comparison crosses the threshold. The number of trees reduces tree-level variance under certain settings; it does not compensate for six training rows or two training identities.

## 9. Threshold and score calibration

`_positive_scores` uses the SVC decision value transformed through a sigmoid, or the forest's `predict_proba` probability for class `1` (genuine). Score direction is consistent in code: higher means stronger genuine evidence. The Random Forest value is a model probability estimate, not a guarantee of calibration. The SVM sigmoid is explicitly just a monotonic transform and is not probability calibration.

`_select_threshold` evaluates validation scores and chooses the threshold minimizing `(FAR+FRR)/2`; ties prefer lower FAR and then a higher/stricter threshold. Test scores are computed only after threshold selection. That sequencing avoids direct test-set threshold tuning, but the validation cohort has just two identities. Its 36 pair rows are reused combinations of nine images, not 36 independent validation cases.

For the SVM, all validation scores tie at `s=0.42748066165192905`. The stored threshold is `t=0.4274806616519291`, with `t-s=5.55e-17` (one representable double-precision step at this magnitude). Since acceptance uses `score >= threshold`, the entire validation set is classified as impostor. This threshold is an outcome of the tie-breaker when all scores are identical: it selects the stricter all-negative boundary among tied HTER choices. It is not an isolated off-by-one bug; changing it would not create ranking information, and validation AUC remains 0.50. **Do not fix this by moving the threshold to admit genuine cases.** The score collapse must be addressed and the model retrained only under a valid protocol with adequate data.

Neither saved threshold should be considered a deployable threshold. In particular, current threshold calibration is pair-level, while production inference aggregates multiple reference comparisons using a maximum. The aggregation mismatch is documented next.

## 10. Reference aggregation

The `verify` endpoint in `backend/app/main.py` extracts one probe, scores it against each stored reference for the claimed participant, then chooses the comparison with the maximum score. Training and threshold selection instead score individual sample pairs. Pair-level validation therefore does not reproduce the deployed gallery decision rule.

### Aggregation choices

| Strategy | Advantage | Risk / requirement |
|---|---|---|
| Maximum | A single good reference can match a probe despite capture variation. | False-accept risk rises with gallery size; a threshold must be calibrated for a fixed or explicitly modeled gallery size. |
| Mean | Uses every reference and is less sensitive to one unusually high score. | Poor references can suppress a genuine probe; needs consistent reference quality and count. |
| Median | Robust to a small number of outlying reference scores. | Can reject genuine probes if fewer than half of references are representative; score distribution changes with small gallery sizes. |
| Top-k mean | Compromise between maximum and mean; limits influence of poor references. | `k` and gallery size must be fixed/validated; choosing `k` on test data is leakage. |
| Fixed reference count | Makes aggregation and calibration more comparable across identities. | Requires a defined enrollment protocol and handling for missing/low-quality references. |

An offline validation-only diagnostic used participants `5` and `6`, excluding the probe itself from a genuine claimant's references. It produced 9 genuine and 9 impostor claim trials for each strategy. The **already stored pair threshold** was applied only to illustrate mismatch; it was not selected or changed for these aggregators.

| Model / aggregation | Genuine passing at stored threshold | Impostor passing at stored threshold |
|---|---:|---:|
| SVM / max, mean, median, top-2 mean | 0 / 9 for every strategy | 0 / 9 for every strategy |
| RF / max | 8 / 9 | 5 / 9 |
| RF / mean | 1 / 9 | 0 / 9 |
| RF / median | 1 / 9 | 1 / 9 |
| RF / top-2 mean | 3 / 9 | 3 / 9 |

These numbers are diagnostic and highly uncertain: only two validation identities are involved. They show that the pair threshold does not transfer consistently to gallery aggregation. A proper experiment must first choose one aggregation rule and enrollment count using validation participants; then generate validation trials with the exact production reference-exclusion and aggregation semantics, calibrate a threshold on those scores, freeze both, and evaluate once on separate identities.

## 11. Controlled verification tests

Scores below are generated offline using the saved artifacts. `RF refs`/`SVM refs` list scores in reference-ID order. The current model thresholds are SVM `0.4274806616519291` and RF `0.425`. A true `same-file` case means the exact probe file is also one gallery reference; all other “same identity” tests exclude the probe sample from its reference list. Scores are not confidence percentages.

| Case | Claim / probe | Reference IDs | SHA duplicate? | Detections / selected crop | SVM scores; aggregate → decision | RF scores; aggregate → decision |
|---|---|---|---|---|---|---|
| Exact same enrolled file | Claim 111; probe `557f04f5` | Same sample `557f04f5` | **Yes** | 2; 256×256 | 0.42748066165192905 → **reject** | 0.55 → **accept** |
| Different same-person image, low illumination | Claim 111; probe `557f04f5` | `861f6254`, `5feace00`, `69a19f73`, `c898966c` | No | 2; 256×256 | four identical 0.42748066165192905; max → **reject** | 0.450, 0.420, 0.455, 0.440; max 0.455 → **accept** |
| Different-person probe | Claim 111; participant 2 probe `4aff2520` | `861f6254`, `5feace00`, `69a19f73`, `c898966c`, `557f04f5` | No | 1; 100×100 | five identical 0.42748066165192905; max → **reject** | 0.385, 0.395, 0.435, 0.420, 0.435; max 0.435 → **accept** |
| Same-person illumination contrast | Claim 111; probe `557f04f5` (brightness 48.87), compare `861f6254` (brightness 169.21) | `861f6254` only | No | Probe 2; crop 256×256 | 0.42748066165192905 → **reject** | 0.450 → **accept** |
| Moderate pose variation | No pose-annotated probe available | — | — | — | **NOT TESTABLE** | **NOT TESTABLE** |
| Invalid bytes / undersized image | In-memory invalid diagnostic inputs only; no participant ID | — | No | Extractor rejects before classifier | **NOT TESTABLE** | **NOT TESTABLE** |

The recorded low-light probe is not a controlled lighting experiment: camera, framing, pose, and session differ along with brightness. It is evidence for this particular sample pair only. The invalid-input behavior follows the preprocessing validation path; because no feature vector is produced, it has no model score or authentication decision. No invalid or synthetic diagnostic input was stored.

This controlled check reproduces the user-reported RF exact-match score `0.55` and SVM score `0.42748066165192905` for the sample/reference pair. The RF accepts a known different-participant probe as participant `111` using max aggregation, confirming a false acceptance on this diagnostic probe. It was not added to the saved evaluation and is not an independent test result.

## 12. Comparative experiment design

No model was retrained in this audit and no alternative result is claimed. A defensible comparison should proceed as follows:

1. **Collect a larger, consented identity cohort** with multiple separately captured sessions per participant. Define enrollment and probe sessions before collecting the final test cohort. Record face visibility, pose, illumination, camera, and quality metadata; retain source-sample IDs and hashes.
2. **Partition participants before any fitted preprocessing.** Reserve disjoint training identities, validation identities, and a sealed final test cohort. Keep all images and transformed copies from one identity in that identity's partition. The current deterministic split is disjoint, but cohort sizes are inadequate.
3. **Compare descriptors on identical samples and splits:** HOG-only (8,100), LBP-only (10), and HOG+LBP (8,110). Fit any dimensionality reduction using training data only. Include PCA as a traditional, unsupervised reduction candidate only where training identity/sample count supports stable components; select component count on validation data. Do not fit PCA on all participant images.
4. **Compare classifiers:** RBF SVM and Random Forest using the same participant and pair protocol, scaler fit on training pairs only, and validation-only hyperparameter selection. Include a transparent cosine/nearest-template baseline; report it as a baseline, not as a learned classifier.
5. **Pre-register the gallery rule and reference count** (for example, fixed number of enrollment references and top-k mean). Generate validation trials using the same gallery construction and aggregation as inference. Select classifier/profile/aggregation and threshold on validation participants only.
6. **Freeze the complete decision system**—extractor, PCA if used, classifier, aggregation, threshold, quality rejects, software versions, sample manifest, and hashes—before evaluating the final test identities once.
7. Report accuracy, precision, recall, F1, ROC-AUC, FAR, FRR, EER and threshold, confusion matrix, score distributions, genuine/impostor counts, identity-level results, and uncertainty intervals. Include the count of participants, sessions, reference templates, probes, and pair dependencies. Do not interpret pair trials as independent observations.

Alternative pair representations such as absolute difference alone, cosine distance, or a compact concatenation can be included as secondary validation-selected experiments. They should not be introduced after looking at final-test outcomes. Raw concatenated elementwise products of 8,110 descriptor values are particularly high-dimensional and should be justified against simpler baselines.

## 13. Recommended architecture and prioritized fixes

### Priority 0 — Do not rely on these models for access decisions

This follows from the SVM accepting no genuine trial and the RF accepting a controlled held-out impostor, plus the tiny identity cohort. Preserve the existing artifacts for reproducibility, but label them research-only until a new study is completed.

### Priority 1 — Fix evaluation/inference parity

Define a fixed enrollment reference protocol and explicit aggregation (`max`, mean, median, or top-k). Make training/validation trial generation use that same rule, including removal of the probe from its claimed identity's gallery. Calibrate a threshold only on validation identities under this exact protocol. Record gallery size because maximum-score false-accept risk depends on it. Do not adjust the present thresholds manually.

### Priority 2 — Increase independent identity and session coverage

The model cannot be repaired by tuning on the current six participants. Gather more participants and multiple sessions, with enough separate people in all three cohorts to estimate person-to-person variation and threshold uncertainty. Ensure every participant has multiple independent captures and that acquisition conditions are balanced across identities.

### Priority 3 — Improve and audit face localization

Add box-level diagnostics and reject/flag implausible candidates. Use detector confidence where the detector provides it, or evaluate a better traditional detector; apply non-maximum suppression only to overlapping duplicate windows, not as a substitute for face validation. Track selected crop previews for enrollment and probes. Validate detector precision/recall on labeled face and non-face examples. Keep preprocessing identical between enrollment and inference.

### Priority 4 — Start with simpler, interpretable baselines

Compare HOG, LBP, combined features, and a cosine/nearest-template baseline before fitting a flexible classifier. Consider PCA only when fitted on training images and supported by sufficient data. The present 8,110-value handcrafted descriptor and 16,221-value pair vector should not be presumed superior merely because the dimensions are large.

### Priority 5 — Make artifacts reproducible

For future models save the exact training sample IDs and SHA-256 manifest, participant/session split, extractor parameters/version, fitted scaler and any PCA, estimator parameters, validation score distributions, gallery aggregation, threshold selection procedure, library versions, source revision, and creation time. This binds the saved evaluation to an identifiable data/code snapshot.

## 14. Additional data requirements

The present corpus has six identities: two training identities, two validation identities, and two test identities; 20 face files; and only one participant with multiple sessions. The pair count must not be used to imply an adequate sample size.

For a meaningful next study, collect multiple independent enrollment and probe images per participant over separate sessions, including variation in lighting, camera distance, framing, moderate pose, and expression. Keep session and condition labels. Include genuine probes and impostor claims designed in advance, and avoid repeated near-identical frames dominating any split. Use a substantially larger participant pool with enough identities in training, validation, and a sealed test cohort; practical cohort sizes should be planned with a power/precision analysis rather than asserted from this tiny pilot. Preserve consent, data minimization, access control, and a deletion process that also invalidates dependent models and reports.

## Conclusion

The primary failure is not one bad threshold. The SVM has no ranking information on unseen current comparisons, and the RF's small apparent advantage comes from a model trained on six dependent pair rows and calibrated on only two people. The example Haar count also includes a background false positive, though the selected crop is correct. Gallery maximum scoring is not represented in the pair-level threshold calibration and accepts a held-out impostor in this diagnostic run.

The artifacts remain useful for documenting and reproducing this failure, but neither should be treated as a reliable verifier. A scientifically valid correction requires more independent participants and sessions, validation that matches the production gallery rule, and a sealed participant-disjoint evaluation after all model and threshold choices are frozen.

---

## Phase 1 implementation update — 2026-11-07

The historical audit above records the read-only diagnosis and original artifacts. The following is a later implementation update; it does not replace or revise those historical results.

### Implemented

- Added the versioned decision contract `gallery_mean_v1` with arithmetic **mean** aggregation. Live single-modality and early-fusion verification now return per-reference score details, reference/session IDs, valid-reference count, aggregate score, calibrated threshold, final decision, protocol, model ID, and an exact-file SHA-256 duplicate/replay indicator. Replay is explicitly not treated as liveness or proof of physical identity.
- Kept pair-level classifier fitting on training participants, while constructing validation/test probes against participant galleries. Genuine probes are excluded by sample ID; impostor galleries belong to the claimed identity. The same `score_gallery` helper performs mean aggregation in evaluation and live inference.
- Calibrated HTER thresholds from gallery-level validation scores only. Validation score count/range/standard deviation, AUC, genuine/impostor distributions, histogram-overlap estimate, and raw SVM decision range are recorded. Identical validation scores or validation AUC ≤ 0.5 mark a candidate invalid; no threshold is selected for these cases and the test cohort is not scored.
- Added unique experiment model/report paths with protocol/profile, split participant IDs, per-sample ID/session/hash manifest (including face/voice source hashes for fusion), feature configuration/dimensions, estimator parameters, validation/test metrics, Python/scikit-learn versions, timestamp, and experiment ID.
- Legacy artifacts remain unmodified and are reported as legacy. New verification returns HTTP 409 for legacy or degenerate artifacts. The UI distinguishes legacy, gallery-calibrated candidate, calibration-valid, and degenerate status and displays the aggregation, gallery size, mean, threshold, individual scores, and replay warning.

### Verification evidence

- Backend suite: `43 passed` using `python -m pytest -q --basetemp=..\pytest-tmp tests` from `backend`.
- Frontend production build: passed (`tsc -b` and Vite production bundle).
- Synthetic tests cover mean aggregation, empty gallery errors, probe exclusion, claimed-reference ownership, common evaluation/inference scoring, disjoint cohorts, exact-file replay detection, individual reference score output, legacy compatibility rejection, degenerate SVM behavior, and unique artifact persistence without overwriting a legacy artifact.
- Read-only SHA-256 preservation check after tests/build matched the pre-implementation audit snapshot: database `38263d0ec76bd6ad88ea5563685c9d533e753835fbf5ba0cca8e4652b96d287f`, `face_svm.joblib` `fa17271c9c2a169de334c02351ceaa1d3fe1a58c969d0c8ae617aa2466f464f7`, and `face_random_forest.joblib` `1bc6d24e8e99b2558f21f32ea9344bb9cdfc6364920668c5a7221949ca24ee8d`. Their observed timestamps and sizes also remain unchanged.
- No local participant data was retrained or re-evaluated. Synthetic test results are implementation tests, not biometric accuracy evidence.

### Current blocker

The existing face models are still legacy pair-threshold artifacts. They are intentionally rejected by the new endpoint with HTTP 409 and were preserved byte-for-byte. A new gallery candidate cannot be scientifically established with the current six-person cohort; the participant-disjoint split gives only two identities to each cohort, and the previous audit shows the tiny model fit is unreliable. More independent participants and sessions are required before a valid gallery threshold and unbiased test result can be claimed. Until such a candidate is trained on suitable data, the new endpoint has no compatible face model to use.

# VeriSense final LFW face-verification optimization

**Run:** `lfw_final_20261108T071750248057Z`
**Source experiment:** `lfw_resume_20261108T055847752536Z`
**Protocol:** saved `improved_v2` descriptors and `gallery_mean_v1` arithmetic mean of three reference scores
**Production activation:** none. The active ORL model, threshold, registry, and database were not changed.

## Executive summary

The existing LFW feature cache, manifest, participant split, gallery allocation, balanced pair manifest, six trained baseline artifacts, and baseline metrics were validated and reused. The 13,233 source images were **not re-extracted**. All 33 new validation candidates completed: 24 HOG/Combined SVM hyperparameter settings, eight PCA settings, and one L2-normalized HOG setting.

The validation-selected research candidate is **PCA(HOG), 512 components, RBF SVM** (`pca_512_svm`). It reached validation AUC **0.8591** and HTER **20.30%** at threshold **0.5243146873** (FAR 8.45%, FRR 32.14%). The historical Combined HOG+LBP SVM validation HTER was 23.30%, so the PCA candidate improved the validation HTER by about 3.01 percentage points.

On the already-used 56-identity LFW test cohort, the selected candidate scored accuracy **88.31%**, AUC **0.8630**, FAR **8.87%**, FRR **39.88%**, and EER **21.43%** at its frozen validation threshold. This test cohort and its gallery allocation had already been evaluated in the previous LFW experiment. This is a continued benchmark measurement, **not a fresh independent confirmation**. The historical Combined SVM test HTER was 21.79%; the PCA candidate's test HTER was 24.38%. Its lower FAR came with a materially higher FRR, so the test results do not support replacing the existing research baseline.

No candidate is production-ready. The best validation candidate is a 512-component PCA descriptor with a 1,025-value pair vector, while the production registry requires the 8,110-value Combined descriptor, 16,221-value pair vector, and its normal RBF-SVC scoring contract. The strict loader rejected the research artifact. No production compatibility code or activation was attempted.

## 1. Reused inputs and integrity checks

The runner checked these saved inputs before training:

- Feature cache: [`feature_cache.npy`](../data/experiments/lfw_classical_adaptive/lfw_20261108T045121280539Z/feature_cache.npy), shape **13,233 × 8,110**, SHA-256 `133d7e828248d147a8890776a0185a65372627581c80d7685110d71626a5c623`.
- Sample manifest SHA-256: `587cfc609cd0dd83211d525f266a4c2eb51d3e654561695e79123d3b111c30a2`. It records source file hashes, extraction status, quality metadata, identity, and partition.
- The cache has 12,155 retained, usable descriptors; all were finite and had 8,110 values. The other 1,078 cache rows were excluded for the documented no-face, ambiguous multi-detection, or duplicate reasons; their rows are not included in training or gallery trials.
- The saved pair manifest has **2,000 unique pair rows: 1,000 genuine and 1,000 impostor**. Every label was checked against the source identity labels and each endpoint was checked as usable.
- The saved participant split is unchanged: **1,443 training identities, 56 validation identities, 56 test identities**. Identity intersections across cohorts are empty. Exact ID lists are in the copied [`identity_split.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/identity_split.json).
- Validation and test each retain the saved three-reference/three-probe allocation per identity. Reference and probe sample IDs are distinct. The exact allocations are in [`gallery_allocation.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/gallery_allocation.json).
- All six old LFW model artifact hashes matched the existing hash manifest; their saved comparison metrics were loaded as historical baselines. The copy of the source [`training_pair_manifest.csv`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/training_pair_manifest.csv) is preserved with this run.

Validation and test use the existing gallery claims: 168 genuine and 1,680 impostor trials per cohort. Each probe has one genuine claim and ten impostor claims. Those impostor claims reuse probes and galleries and are correlated; they are not 1,680 independent people.

## 2. Historical LFW baselines

These are the fixed earlier results supplied for comparison. They were not refit or used to choose new settings using test performance.

| Existing candidate | Test accuracy | Test AUC | FAR | FRR |
|---|---:|---:|---:|---:|
| HOG + SVM | 85.39% | 86.47% | 13.15% | 29.17% |
| HOG + Random Forest | 76.68% | 75.85% | 21.73% | 39.29% |
| LBP + SVM | 62.88% | 61.65% | 35.83% | 50.00% |
| LBP + Random Forest | 57.58% | 60.70% | 42.38% | 42.86% |
| Combined HOG + LBP + SVM | 86.20% | 86.49% | 12.02% | 31.55% |
| Combined HOG + LBP + Random Forest | 73.48% | 79.23% | 26.49% | 26.79% |
| ORL Combined SVM at its original threshold | 33.23% | 73.86% | 72.80% | 6.55% |

The ORL row is the saved, fixed-threshold LFW domain-comparison result, not a recalibrated ORL model.

## 3. New SVM hyperparameter search

The 24 raw-descriptor candidates used the saved pair manifest, the existing pair representation (absolute difference, elementwise product, cosine similarity), and a `StandardScaler` fitted only on the 2,000 training pair rows. Search values were exactly `C={0.1, 1, 10, 100}` and `gamma={scale, 0.001, 0.01}` for both HOG and Combined features.

| Descriptor | C | Gamma | Validation AUC | FAR | FRR | HTER | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG | 0.1 | scale | 0.8398 | 28.63% | 20.24% | 24.43% | 0.454307 |
| HOG | 0.1 | 0.001 | 0.6662 | 34.76% | 35.71% | 35.24% | 0.500000 |
| HOG | 0.1 | 0.01 | 0.5000 | 0.00% | 100.00% | 50.00% | 0.500000 |
| HOG | 1 | scale | 0.8486 | 18.39% | 27.98% | 23.18% | 0.505580 |
| HOG | 1 | 0.001 | 0.6661 | 34.76% | 35.71% | 35.24% | 0.500000 |
| HOG | 1 | 0.01 | 0.5000 | 0.00% | 100.00% | 50.00% | 0.500000 |
| HOG | 10 | scale | 0.8449 | 17.80% | 30.36% | 24.08% | 0.518437 |
| HOG | 10 | 0.001 | 0.6662 | 34.76% | 35.71% | 35.24% | 0.500000 |
| HOG | 10 | 0.01 | 0.5000 | 0.00% | 100.00% | 50.00% | 0.500000 |
| HOG | 100 | scale | 0.8449 | 17.80% | 30.36% | 24.08% | 0.518437 |
| HOG | 100 | 0.001 | 0.6662 | 34.76% | 35.71% | 35.24% | 0.500000 |
| HOG | 100 | 0.01 | 0.5000 | 0.00% | 100.00% | 50.00% | 0.500000 |
| Combined | 0.1 | scale | 0.8401 | 17.44% | 31.55% | 24.49% | 0.465232 |
| Combined | 0.1 | 0.001 | 0.6662 | 34.35% | 36.31% | 35.33% | 0.500000 |
| Combined | 0.1 | 0.01 | 0.5000 | 0.00% | 100.00% | 50.00% | 0.500000 |
| Combined | 1 | scale | 0.8488 | 17.44% | 29.17% | 23.30% | 0.509144 |
| Combined | 1 | 0.001 | 0.6662 | 34.35% | 36.31% | 35.33% | 0.500000 |
| Combined | 1 | 0.01 | 0.5000 | 0.00% | 100.00% | 50.00% | 0.500000 |
| Combined | 10 | scale | 0.8450 | 20.71% | 26.79% | 23.75% | 0.510182 |
| Combined | 10 | 0.001 | 0.6662 | 34.35% | 36.31% | 35.33% | 0.500000 |
| Combined | 10 | 0.01 | 0.5000 | 0.00% | 100.00% | 50.00% | 0.500000 |
| Combined | 100 | scale | 0.8450 | 20.71% | 26.79% | 23.75% | 0.510182 |
| Combined | 100 | 0.001 | 0.6662 | 34.35% | 36.31% | 35.33% | 0.500000 |
| Combined | 100 | 0.01 | 0.5000 | 0.00% | 100.00% | 50.00% | 0.500000 |

The non-scale gamma settings did not improve validation ranking. `gamma=0.01` yielded a degenerate all-negative operating point on validation. The best raw HOG setting is a small improvement over the historical Combined validation HTER, but the strict production registry does not accept HOG-only descriptors.

## 4. PCA and feature configuration comparisons

PCA was fitted using only the **5,809 usable images from training identities**. It used deterministic randomized PCA (`random_state=20261114`); no validation or test image was used to fit PCA. The reported variance is the cumulative explained variance in the training images.

| Configuration | Components | Training variance retained | Validation AUC | FAR | FRR | HTER | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCA(HOG) | 64 | 34.78% | 0.8464 | 18.10% | 27.38% | 22.74% | 0.510551 |
| PCA(HOG) + LBP | 64 | 34.78% | 0.8314 | 15.60% | 32.74% | 24.17% | 0.519580 |
| PCA(HOG) | 128 | 44.72% | 0.8526 | 13.33% | 29.76% | 21.55% | 0.518101 |
| PCA(HOG) + LBP | 128 | 44.72% | 0.8452 | 18.33% | 26.79% | 22.56% | 0.497963 |
| PCA(HOG) | 256 | 57.08% | 0.8605 | 22.80% | 20.24% | 21.52% | 0.474693 |
| PCA(HOG) + LBP | 256 | 57.08% | 0.8525 | 13.10% | 32.74% | 22.92% | 0.516202 |
| **PCA(HOG)** | **512** | **71.36%** | **0.8591** | **8.45%** | **32.14%** | **20.30%** | **0.524315** |
| PCA(HOG) + LBP | 512 | 71.36% | 0.8511 | 14.23% | 29.76% | 21.99% | 0.503434 |
| L2-normalized HOG | — | — | 0.8485 | 18.45% | 27.98% | 23.21% | 0.505563 |
| Historical Combined SVM | — | — | 0.8488 | 17.44% | 29.17% | 23.30% | 0.509142 |

On this validation allocation, appending the original 10-value LBP histogram to PCA-HOG did not improve HTER at any tested component count. L2-normalizing HOG changed the score distribution but did not improve HTER over raw HOG. These are validation findings for this split, not general claims that LBP is unhelpful.

The selected PCA-HOG sample vector has 512 values and its pair vector has **1,025** values. PCA-HOG+LBP has a 522-value sample vector and a 1,045-value pair vector. The PCA candidates apply PCA to image descriptors **before** constructing pair features.

## 5. Frozen candidate and final benchmark result

The selection rule was validation-only: minimize HTER, then lower FAR, then lower FRR, then deterministic candidate key. Thresholds for all candidates were saved in [`thresholds_frozen_before_test.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/thresholds_frozen_before_test.json) before final-test scoring. The selected threshold is **0.524314687264232**.

### Validation

| Trials | Accuracy | AUC | FAR | FRR | HTER | EER | Confusion matrix (TN / FP / FN / TP) |
|---|---:|---:|---:|---:|---:|---:|---|
| 168 genuine + 1,680 impostor | 89.39% | 0.8591 | 8.45% | 32.14% | 20.30% | 22.62% | 1,538 / 142 / 54 / 114 |

### Final test cohort (previously evaluated historically)

| Trials | Accuracy | AUC | FAR | FRR | HTER | EER | Confusion matrix (TN / FP / FN / TP) |
|---|---:|---:|---:|---:|---:|---:|---|
| 168 genuine + 1,680 impostor | 88.31% | 0.8630 | 8.87% | 39.88% | 24.38% | 21.43% | 1,531 / 149 / 67 / 101 |

The 500-resample participant-cluster bootstrap used 56 test identities (seed `20261115`). Percentile intervals were: accuracy **86.71–89.80%**, FAR **7.29–10.54%**, FRR **32.74–49.40%**. These intervals capture participant resampling within the same LFW cohort, not uncertainty about webcam-domain performance.

The historical Combined SVM had test accuracy 86.20%, AUC 0.8649, FAR 12.02%, FRR 31.55%, and HTER 21.79%. The PCA candidate's test FAR is lower, but FRR and HTER are higher; its AUC is slightly lower. Because test results cannot choose or tune a candidate, this comparison is descriptive only. The next model-development decision should retain the existing Combined SVM as the **backend-compatible research baseline** unless a new, independently collected validation cohort confirms a useful improvement.

## 6. Balanced and adaptive thresholds

The balanced threshold minimized validation HTER. A separate validation-only conservative point selected the lowest-FRR threshold among points with empirical validation FAR ≤1%:

| Operating point | Threshold | Validation FAR | Validation FRR | Validation HTER | Test FAR | Test FRR |
|---|---:|---:|---:|---:|---:|---:|
| Balanced global | 0.524315 | 8.45% | 32.14% | 20.30% | 8.87% | 39.88% |
| Conservative global | 0.589761 | 0.89% | 63.10% | 31.99% | 1.19% | 68.45% |

The empirical 1% validation target is not a population guarantee: claims reuse the same 56 validation subjects and galleries. On the test set, the frozen conservative point had confusion counts TN=1,660, FP=20, FN=115, TP=53.

Quality boundaries were the validation score tertiles from the pre-existing quality scalar; thresholds were fitted only on validation trials. Each category met the code's 50-genuine / 500-impostor / 15-subject minimum, but all claims remain correlated:

| Category | Validation genuine / impostor | Actual subjects | Threshold | Validation FAR / FRR |
|---|---:|---:|---:|---:|
| GOOD | 56 / 560 | 37 | 0.524630 | 7.50% / 30.36% |
| ACCEPTABLE | 56 / 560 | 41 | 0.532483 | 6.79% / 33.93% |
| POOR | 56 / 560 | 38 | 0.524315 | 9.29% / 33.93% |

The POOR threshold was floored at the global threshold and was not relaxed. Applying the category thresholds produced the same validation HTER as the global threshold (20.30%), so the selected policy is the simpler **global threshold**. Existing hard quality warnings still mean `RECAPTURE_REQUIRED`; the categories do not make poor input more permissive. On test, 11 trials received the quality recapture status. The report records the adaptive-policy comparison in [`selected_test_result.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/selected_test_result.json); no threshold was adapted from production decisions.

## 7. RBF implementation, runtime, and memory

To keep the requested grid feasible, the runner reused each descriptor's training pair matrix, training-fitted scaler, and RBF Gram matrices across the four `C` values. The estimator is a mathematically equivalent precomputed-kernel RBF SVC. A synthetic parity test compared it with the normal `StandardScaler` + RBF `SVC` scoring path; the maximum score difference was **9.3×10⁻⁸**. Gallery scoring uses the same positive-decision sigmoid direction and arithmetic mean of exactly three reference scores. The serialized research candidates require the supplied research adapter because `SVC(kernel="precomputed")` does not expose ordinary input-space support vectors.

Runtime and memory records:

- The 33 per-candidate validation timings sum to **288.9 seconds**; candidate elapsed times ranged from 2.3 to 12.5 seconds. These include validation scoring and model setup.
- The randomized PCA fit duration was **not captured** in the saved checkpoint; it is marked unavailable in run metadata rather than reported as zero. The finalization pass took about 45 seconds and reused the saved validation results/PCA transform and persisted test trials. It did not rescore the test cohort.
- Largest balanced float32 pair matrix: 2,000 × 16,221 = **129,768,000 bytes (123.8 MiB)**. PCA working-array estimate: **475,956,000 bytes (454 MiB)**. These estimates are below the 6 GiB experiment budget. Peak process RSS was not sampled during the completed grid, so a measured peak is unavailable.
- No 5,000-pairs-per-class matrix was constructed. Pair features are generated from the saved 1,000+1,000 pair manifest. The disk-backed original feature cache was read-only.

## 8. Production compatibility and selection decision

`backend/app/model_registry.py` enforces `improved_v2`, an 8,110-value combined sample descriptor, a 16,221-value pair descriptor, and the registered normal RBF-SVC artifact schema. The selected PCA candidate has a 512-value sample descriptor, a 1,025-value pair representation, an external PCA transform, and precomputed-kernel SVC scoring. The production loader was invoked read-only and **rejected** it (`Candidate artifact metadata is incomplete: 'result'`). Even with registry metadata added, support would require an explicit PCA descriptor/transform schema, 512/1,025 dimensions, and an inference scorer for precomputed RBF SVC. The strict loader was not weakened.

The raw HOG winner uses 8,100 sample and 16,201 pair values, which also fails the registry's Combined-only dimension contract. The new raw Combined SVM's best validation setting (`C=1`, `gamma=scale`) reproduces the historical Combined validation HTER and does not meaningfully improve it. Its saved experiment model also uses the research precomputed-kernel adapter. Therefore:

- **Selected validation research candidate:** PCA(HOG)-512 SVM.
- **Existing backend-compatible LFW research baseline:** Combined HOG+LBP SVM.
- **Production active model:** unchanged deployed ORL Combined HOG+LBP SVM.
- **Activation:** not performed. No registry, active pointer, production API, threshold, or model artifact was changed.

## 9. Artifacts and reproducibility

All final outputs are isolated under [`data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/):

- [`comparison.csv`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/comparison.csv) and [`comparison.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/comparison.json): every new validation configuration and fixed historical baselines.
- [`validation_progress.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/validation_progress.json): all 33 candidate validation results and timings.
- [`thresholds_frozen_before_test.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/thresholds_frozen_before_test.json): frozen selection, threshold, conservative point, adaptive review, and validation candidate table.
- [`validation_selected_trials.csv`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/validation_selected_trials.csv), [`test_selected_trials.csv`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/test_selected_trials.csv), and [`adaptive_test_trials.csv`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/adaptive_test_trials.csv): probe IDs, claims, references, individual scores, means, labels, and decisions.
- ROC data and plots: [`selected_validation_roc.csv`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/selected_validation_roc.csv), [`selected_test_roc.csv`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/selected_test_roc.csv), validation/test ROC plots, [`validation_far_frr.png`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/validation_far_frr.png), and genuine/impostor score distribution plots.
- PCA transforms for 64, 128, 256, and 512 components under `pca_transforms/`; the selected PCA-SVM and one validation winner per feature family are under `models/`.
- [`candidate_artifact_hashes.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/candidate_artifact_hashes.json), [`run_metadata.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/run_metadata.json), and [`production_preservation.json`](../data/experiments/lfw_classical_final/lfw_final_20261108T071750248057Z/production_preservation.json).
- Reproducible runner: [`run_lfw_final_optimization.py`](../scripts/run_lfw_final_optimization.py).

Selected artifact: `models/pca_512_svm.joblib`, SHA-256 `4bb610a8b65daa9742452131649dba0667898a37afb6fd63103d3c0e6545d1b8`. It contains the fitted training-only PCA transform, fitted pair scaler, precomputed-RBF SVC state, validation threshold, descriptor configuration, and protocol metadata. It is research-only and not a production-loader-compatible artifact.

Other retained candidate hashes are listed in `candidate_artifact_hashes.json`. The full 33-way hyperparameter search results are saved; model files are retained for each feature-family validation winner rather than serializing every large support-vector set.

Two earlier isolated runner attempts are also marked with `run_status.json`: the initial direct-kernel pilot was stopped after one slow candidate, and a subsequent validation-complete run hit a report-serialization bug before the final test. The final run above resumed its saved validation checkpoint, fixed report generation, and used the persisted one-pass test trial scores. These incomplete folders contain no active or production artifacts.

## 10. Preservation and automated tests

Read-only before/after SHA-256 checks matched:

| Protected file | SHA-256 before and after |
|---|---|
| `data/verisense.sqlite3` | `ba477a00f5ec22bdcc226d3fad12bda61a297856773a528b62aada52fb1ab8fb` |
| `data/models/active_face_model.json` | `9d6bec67a307281ac65a99c9895794d747c7c73e30ab03045772a0b99f82acd8` |
| Deployed ORL model artifact | `fdc420cbd48f8d8881fd028947546b90c198547476c45d86acb7a055a9ab25a2` |

The initial database hash differs from the value in an older report, but this run recorded the current file hash before work and verified that exact hash remained unchanged after work. The source LFW cache and earlier experiment artifacts were only read.

Backend tests: **68 passed** (`python -m pytest -q --basetemp=.pytest-lfw-final-tmp2 tests` from `backend`). The added focused tests cover identity-only PCA sample selection, HOG/Combined/PCA pair dimensions, pair labels and finite values, precomputed-RBF score equivalence, and artifact serialization/reload. No frontend files changed, so no frontend build was run.

## Limitations and recommendation

The LFW test cohort was already evaluated in the previous experiment, and the gallery claims reuse 56 identities and the same probe/gallery assignments. LFW portraits are web-collected images, not consenting VeriSense webcam sessions. The category estimates and pair-level counts do not establish independent population error rates. This work is a bounded research comparison only.

Keep the deployed ORL model and threshold as they are. Keep the existing Combined LFW candidate as the backend-compatible research baseline. Treat PCA-HOG-512 as a promising validation result for further study, not as a replacement: its score adapter and dimensionality are unsupported by the production registry, its previously exposed test cohort showed higher HTER than the historical Combined candidate, and an independent consented camera cohort is still required.

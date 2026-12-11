# VeriSense LFW classical face verification experiment

**Completed:** 2026-11-08 UTC
**Dataset:** `datasets/face/LFW/`
**Protocol:** `improved_v2` features with `gallery_mean_v1` three-reference mean scoring
**Production status:** No model activated; the deployed ORL model and its threshold remain unchanged.

## Executive summary

The LFW archive was present and readable. All 13,233 images in 5,749 identity folders were passed through the existing VeriSense `improved_v2` extractor. After excluding no-face images, multi-detection images, and exact duplicate content, 12,155 unique finite 8,110-value descriptors remained. The final identity split contains 1,443 training identities, 56 validation identities, and 56 held-out test identities, with no identity overlap.

Six balanced pair-classifier experiments completed. The validation-wide leader was **HOG-only SVM** (HTER 23.21%). The current production artifact validator accepts only the Combined HOG+LBP SVM contract (`improved_v2`, 8,110 sample values and 16,221 pair values); therefore the **best backend-compatible research candidate is Combined HOG+LBP SVM**, selected on validation results subject to that compatibility constraint. It passed the existing artifact validator but was saved only in the experiment directory.

For this candidate, the validation-selected global threshold is **0.5091415**. On 56 test identities, 168 genuine and 1,680 impostor claims, its frozen-threshold results were accuracy 86.20%, AUC 0.8649, FAR 12.02%, FRR 31.55%, and EER 22.02%. These are exploratory LFW results, not evidence of reliable webcam authentication. The existing ORL threshold produced a 72.80% FAR on the same LFW test galleries, demonstrating that the ORL operating point does not transfer to this benchmark.

Validation supported distinct GOOD, ACCEPTABLE, and POOR threshold estimates under the stated minimum evidence counts. The POOR threshold was floored at the global threshold. The adaptive policy was evaluated offline, but **is not wired into the production verification endpoint**. No automatic or manual activation occurred.

## Dataset discovery and extraction

The discovered structure was `datasets/face/LFW/lfw/<identity>/<identity>_NNNN.jpg`; discovery also accepts nested LFW folder names. No archive download was performed.

| Inspection stage | Result |
|---|---:|
| Source images | 13,233 |
| Source identity folders | 5,749 |
| Raw identities with 1 / 2 / 3 / 4 / 5 / 6+ images | 4,069 / 779 / 291 / 187 / 112 / 311 |
| Raw identities with at least 2 images | 1,680 |
| `improved_v2` extraction failures | 103 (all: no Haar face detected) |
| Multiple Haar detections, excluded as ambiguous | 971 |
| Exact duplicate-content files, excluded | 4 |
| Unique successful finite descriptors retained | 12,155 |
| Retained identities with at least 2 / at least 6 successful images | 1,555 / 279 |

The 971 multi-detection cases were rechecked with the production Haar detector and its actual box coordinates were saved. A deterministic 32-case visual sample is available in [the ambiguous-detection montage](../data/experiments/lfw_classical_adaptive/lfw_20261108T045121280539Z/ambiguous_detection_montage.png). Seven of the 971 images had box pairs with IoU above 0.5. The montage also shows group photographs with other people and isolated false windows. The detector alone cannot reliably distinguish those cases, so **all multi-detection samples were excluded** instead of assigning the largest box to the folder identity. They are not all asserted to be false positives.

Quality measurements for the 12,155 retained samples (source brightness, contrast, Laplacian-variance sharpness proxy, and selected crop dimensions) are summarized in [the detector review JSON](../data/experiments/lfw_classical_adaptive/lfw_20261108T045121280539Z/ambiguous_detection_review.json). Brightness median was 99.08 (5th–95th percentile 56.82–152.41), contrast median 61.84 (44.51–82.02), and blur-proxy median 169.431 (52.574–627.843). The existing extractor emitted 39 low-sharpness warnings and 23 extreme-brightness warnings among retained images. These heuristic warnings do not establish identity quality.

The [sample manifest](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/sample_manifest.csv) records identity, relative filename, SHA-256, extraction status/reason, partition, descriptor dimension, and quality metadata for every source image. The disk-backed 8,110-value cache is [stored in the source extraction run](../data/experiments/lfw_classical_adaptive/lfw_20261108T045121280539Z/feature_cache.npy). The resumed training run references it read-only.

## Participant split and gallery construction

Eligible gallery identities had at least six successful, nonduplicate, single-detection images. The fixed split seed is `20261108`. Of 279 eligible identities, 167 went to training, 56 to validation, and 56 to test. The remaining 1,276 identities with two to five successful images were added to training only, producing 1,443 training identities total. Thus the split has 5,809 training, 1,010 validation, and 1,458 test images available, with no identity leakage.

Exact machine-readable identity lists, including all 1,443 training IDs, are in [identity_split.json](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/identity_split.json). Validation identities:

```text
Andre_Agassi, Angela_Bassett, Ari_Fleischer, Arnold_Schwarzenegger, Billy_Crystal, Cameron_Diaz, Carlos_Moya, Celine_Dion, Charles_Taylor, Clay_Aiken, Colin_Farrell, Colin_Powell, Eduardo_Duhalde, Elton_John, Geoff_Hoon, George_Clooney, George_HW_Bush, Hans_Blix, Ian_Thorpe, Jackie_Chan, Jean_Charest, Jeb_Bush, Jiang_Zemin, Jimmy_Carter, John_Abizaid, John_Negroponte, Jose_Manuel_Durao_Barroso, Juan_Carlos_Ferrero, Kim_Clijsters, Li_Peng, Mariah_Carey, Michael_Bloomberg, Monica_Seles, Muhammad_Ali, Nicanor_Duarte_Frutos, Oscar_De_La_Hoya, Paradorn_Srichaphan, Paula_Radcliffe, Pedro_Almodovar, Pierce_Brosnan, Queen_Elizabeth_II, Richard_Gere, Rob_Marshall, Robert_De_Niro, Sarah_Jessica_Parker, Serena_Williams, Sergey_Lavrov, Sheryl_Crow, Silvan_Shalom, Silvio_Berlusconi, Tang_Jiaxuan, Tim_Henman, Tony_Blair, Tony_Stewart, Valery_Giscard_dEstaing, William_Donaldson
```

Test identities:

```text
Adrien_Brody, Ali_Naimi, Amelie_Mauresmo, Ana_Palacio, Ben_Affleck, Bill_Clinton, Bill_Gates, Bill_Simon, Bob_Hope, Charles_Moose, David_Beckham, David_Nalbandian, Dennis_Kucinich, Dick_Cheney, Dominique_de_Villepin, Fernando_Gonzalez, Fidel_Castro, George_W_Bush, Gerhard_Schroeder, Gloria_Macapagal_Arroyo, Guillermo_Coria, Heizo_Takenaka, Hosni_Mubarak, Hugo_Chavez, Igor_Ivanov, James_Kelly, Javier_Solana, Jean_Chretien, Jelena_Dokic, Jennifer_Aniston, Jeremy_Greenstock, John_Kerry, John_Snow, Jonathan_Edwards, Justine_Pasek, Kevin_Costner, Larry_Brown, Lindsay_Davenport, Liza_Minnelli, Luiz_Inacio_Lula_da_Silva, Mark_Philippoussis, Mohamed_ElBaradei, Paul_Burrell, Paul_McCartney, Pervez_Musharraf, Pete_Sampras, Recep_Tayyip_Erdogan, Robert_Redford, Rudolph_Giuliani, Sergio_Vieira_De_Mello, Shimon_Peres, Sophia_Loren, Tommy_Haas, Vladimir_Putin, Wen_Jiabao, Yoriko_Kawaguchi
```

For every validation and test identity, a deterministic allocation selected three reference files and three different probe files. There was no reference/probe file overlap. Each probe produced one genuine claim and ten distinct impostor claims, sampled from other cohort identities; the actual subject and claimed identity remained separate fields. Validation and test each have **168 genuine and 1,680 impostor trials**. Claims share probes and galleries, so 1,680 impostor trials are not 1,680 independent people. The exact gallery sample IDs are in [gallery_allocation.json](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/gallery_allocation.json); trial-level individual reference scores and means are in per-model CSVs in the run directory.

## Training procedure and resource use

All candidates used the repository's pair row: absolute feature difference, elementwise product, and cosine similarity. Feature lengths were HOG 8,100, uniform LBP 10, and combined 8,110; resulting pair lengths were 16,201, 21, and 16,221. HOG and LBP are slices of the same successful `improved_v2` extraction, so detector, crop, lighting adjustment, alignment, resize, and descriptor parameters stayed the same.

The final reproducible run used **1,000 unique genuine pairs and 1,000 unique impostor pairs**. The training identities contained 31,822 possible genuine pairs; genuine sampling was capped at 1,000 and distributed across 1,000 identities (one selected genuine pair per selected identity). Impostor pairs were sampled without replacement using uniform identity selection and then sample selection; the full impostor feature pool was not materialized. Seed: `20261112`. StandardScaler and each estimator were fitted using those training pair rows only.

The RBF SVC used `C=1.0`, `gamma="scale"`, balanced class weights, no probability calibration, and random state 42. The Random Forest used 200 trees, balanced class weights, random state 42, and two workers. No deep learning, neural embeddings, augmentation, or transformed samples were used.

The final largest pair matrix was 2,000 × 16,221 float32 values: **123.76 MiB**. Scaled copies and SVC kernel work add memory, but sampled Windows process working sets during the completed run stayed around 0.8–1.0 GiB, below the 6 GiB experiment-array budget. The initial 2,500-pair-per-class pilot reached about 2.1 GB and was interrupted during SVC validation scoring before it produced a candidate; its extraction cache was reused. This incomplete attempt is explicitly marked in its run directory and is not included in results.

SVC gallery scores use the same StandardScaler, RBF kernel, support vectors, dual coefficients, intercept, and monotone sigmoid direction as the repository's `_positive_scores`. A vectorized RBF kernel implementation was added for research evaluation speed and tested against the existing scorer to 1e-10 tolerance; it does not change the score function or model decision semantics.

## Model and threshold results

Validation thresholds minimized HTER, then FAR, then used a deterministic tie-break. All six thresholds were written to [thresholds_frozen_before_test.json](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/thresholds_frozen_before_test.json) before final test scoring. Test EER is descriptive and its EER threshold was not used for decisions or candidate selection.

Each test row below has 168 genuine and 1,680 impostor claims. Confusion counts use the frozen validation threshold; AUC and EER are computed from the test score ranking.

| Descriptor / classifier | Validation AUC | Validation FAR / FRR | Validation HTER | Frozen threshold | Test accuracy | Test AUC | Test FAR / FRR | Test EER | Test TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| HOG / SVM | 0.8486 | 18.45% / 27.98% | 23.21% | 0.505573 | 85.39% | 0.8647 | 13.15% / 29.17% | 22.02% | 1,459 / 221 / 49 / 119 |
| HOG / Random Forest | 0.7664 | 26.49% / 34.52% | 30.51% | 0.503333 | 76.68% | 0.7585 | 21.73% / 39.29% | 30.27% | 1,315 / 365 / 66 / 102 |
| LBP / SVM | 0.5803 | 37.98% / 47.62% | 42.80% | 0.539240 | 62.88% | 0.6165 | 35.83% / 50.00% | 41.67% | 1,078 / 602 / 84 / 84 |
| LBP / Random Forest | 0.5887 | 41.01% / 44.64% | 42.83% | 0.508333 | 57.58% | 0.6070 | 42.38% / 42.86% | 42.51% | 968 / 712 / 72 / 96 |
| Combined / SVM | 0.8488 | 17.44% / 29.17% | 23.30% | **0.509142** | **86.20%** | **0.8649** | **12.02% / 31.55%** | **22.02%** | **1,478 / 202 / 53 / 115** |
| Combined / Random Forest | 0.7664 | 31.85% / 28.57% | 30.21% | 0.500000 | 73.48% | 0.7923 | 26.49% / 26.79% | 26.73% | 1,235 / 445 / 45 / 123 |

The **global validation leader** is HOG SVM (HTER 23.21%), narrowly ahead of Combined SVM (23.30%). The **selected backend-compatible follow-up** is Combined SVM because the current strict VeriSense loader only accepts the Combined HOG+LBP `improved_v2` descriptor and 16,221-value SVC pair contract. This choice is constrained by validation results and backend compatibility, not test metrics. The Combined SVM achieved a validation AUC of 0.8488 and passed `validate_face_artifact`; its artifact is [combined_svm.joblib](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/models/combined_svm.joblib), SHA-256 `15ff214e1af03ee01558e08209ad74c3589e4df0c4ec3ddaa69fc1740e643863`.

The combined candidate's validation balanced operating point was threshold 0.509142, FAR 17.44%, FRR 29.17%, HTER 23.30%, with TN=1,387, FP=293, FN=49, TP=119. A validation-only conservative point at threshold 0.612232 had empirical FAR 0.89% and FRR 73.21% (TN=1,665, FP=15, FN=123, TP=45). That observed validation point meets the empirical 1% target; it does **not** establish a population FAR guarantee because impostor claims reuse 56 actual and 56 claimed identities. The tradeoff is a very high false-reject rate.

As a fixed-threshold domain comparison, the existing ORL Combined SVM was evaluated on the same test galleries using its original stored threshold 0.4753581687. It scored accuracy 33.23%, AUC 0.7386, FAR 72.80%, FRR 6.55%, and EER 31.79% (TN=457, FP=1,223, FN=11, TP=157). Its threshold was not recalibrated. This benchmark comparison does not authorize replacing the deployed model.

For Combined SVM, participant-cluster bootstrap intervals over 56 actual test identities (500 resamples) were accuracy 84.25%–88.23%, FAR 10.03%–14.26%, and FRR 23.21%–39.29%. These intervals reflect only the sampled LFW participant clusters and should not be interpreted as camera-domain uncertainty bounds.

## Validation-calibrated quality policy

At most three categories were derived from validation quality-score tertiles. The score combines normalized sharpness, contrast, face-crop area, and an extreme-lighting penalty; the exact formula and boundaries are in [adaptive_threshold_policy.json](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/adaptive_threshold_policy.json). A category threshold was fitted only if it had at least 50 genuine trials, 500 impostor trials, and 15 distinct actual subjects. All three validation categories met those minima:

| Category | Validation genuine / impostor | Distinct actual subjects | Threshold | Validation FAR / FRR | Fallback |
|---|---:|---:|---:|---:|---|
| GOOD | 56 / 560 | 37 | 0.517518 | 18.04% / 26.79% | No |
| ACCEPTABLE | 56 / 560 | 41 | 0.513712 | 13.39% / 30.36% | No |
| POOR | 56 / 560 | 38 | 0.509142 | 16.25% / 32.14% | No; threshold floored at global |

The POOR threshold is not lower than the global threshold. Existing extractor warnings for blur, brightness, contrast, or crop area trigger `RECAPTURE_REQUIRED`; the policy does not relax the threshold for a poor sample. The test set had 11 recapture responses (1 genuine and 10 impostor claims). On the 1,837 evaluable claims, adaptive decisions had TN=1,491, FP=179, FN=58, TP=109, FAR 10.72%, FRR 34.73%, and accuracy 87.10%; score-ranking AUC was 0.8639 and descriptive EER was 22.16%. The held-out test was used once to report these results, not to alter category boundaries or thresholds.

The current production endpoint **does not use this adaptive policy**. The policy and evaluation are research artifacts only; production behavior and the active ORL threshold were not changed.

## Figures and experiment artifacts

- [All six ROC curves plus the ORL baseline](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/plots/roc_comparison.png)
- [Genuine/impostor test score distributions](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/plots/test_score_distributions.png)
- [All-candidate validation FAR/FRR curves](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/plots/validation_far_frr.png)
- [Combined SVM validation FAR/FRR](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/plots/combined_svm_validation_far_frr.png)
- [Combined SVM quality-category FAR/FRR curves](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/plots/quality_adaptive_far_frr.png)
- [Six candidate metrics](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/comparison.csv) and [full result JSON](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/comparison.json)
- [Training pair manifest](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/training_pair_manifest.csv)
- [Candidate artifact SHA-256 values](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/candidate_artifact_hashes.json)
- [Adaptive test decisions](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/adaptive_test_trials_combined_svm.csv)

Run ID: `lfw_resume_20261108T055847752536Z`; extraction cache run: `lfw_20261108T045121280539Z`. Software: Python 3.13.3, NumPy 2.2.4, scikit-learn 1.8.0, OpenCV 4.14.0. Seeds: split 20261108, gallery allocation 20261109, pair sampling 20261112, impostor claim sampling 20261113, estimator random state 42. Artifact hashes are recorded for all six models; Combined SVM's hash is listed above.

## Preservation and tests

Before/after SHA-256 checks in [production_preservation.json](../data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/production_preservation.json) matched:

| Protected production file | SHA-256 |
|---|---|
| `data/verisense.sqlite3` | `6f3611620d438c122e33a4e0ea77c4793e995b69481db0278d12a7e7a5b4647e` |
| Deployed ORL artifact | `fdc420cbd48f8d8881fd028947546b90c198547476c45d86acb7a055a9ab25a2` |
| `data/models/active_face_model.json` | `9d6bec67a307281ac65a99c9895794d747c7c73e30ab03045772a0b99f82acd8` |

No model registry, production database, active pointer, production model, frontend, or API behavior was changed. The Combined SVM research artifact was loaded and validated against the current strict artifact loader; **it was not registered or activated**. The production threshold remains `0.4753581686720394`.

Backend suite: **64 passed** using `python -m pytest -q --basetemp=.pytest-lfw-tmp tests` from `backend`. Tests cover dataset discovery, identity split disjointness, duplicate exclusion, gallery allocation, pair labels/balance, metrics, category fallback, artifact reload/hash preservation, and equivalence of vectorized SVC scores to the repository scorer. No frontend files changed, so a frontend build was not run.

## Limits and real-camera follow-up

LFW contains web-collected, heterogeneous portraits; it is not a controlled dataset of VeriSense webcam sessions, and its folder labels do not establish participant consent for a new real-camera study. The 56 test identities are more diverse than the prior ORL test cohort, but each identity still contributes only three selected probes and each probe is reused for multiple impostor claims. The test results remain correlated and benchmark-specific.

Before any webcam-domain calibration or production consideration, collect a separate, explicitly consented dataset: multiple participants; three enrolled references per person; at least five new probes in later sessions; varied lighting, distance, and pose; genuine and independently labeled impostor claims; ground-truth labels recorded by the operator, never inferred from the face model; and participant-disjoint validation and sealed test cohorts. Score each probe against exactly the claimed identity's three references using the same mean protocol. Keep raw images only under a documented consent/retention policy and store trial metadata, hashes, and scores otherwise. No real-camera calibration was performed in this LFW task.

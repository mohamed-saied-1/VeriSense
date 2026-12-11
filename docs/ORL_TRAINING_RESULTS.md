# VeriSense ORL face-model training results

**Run:** run_20261107T160315856420Z
**Completed:** 2026-11-07 UTC
**Protocol:** gallery_mean_v1
**Training status:** six of six candidate experiments completed; none was written into the production model directory.

## Executive summary

The six requested descriptor/classifier combinations were trained using the ORL images and the existing classical improved_v2 preprocessing. The experiment reused the repository's pair, score_gallery, _select_threshold, _threshold_rates, _curve, and split_participants functions. Training used 750 genuine and 750 deterministically sampled impostor pairs. Validation and test each used three valid references and three different valid probes per identity.

The candidate chosen by the validation-only selection rule was **combined HOG+LBP with RBF SVM**. Its validation HTER was 6.85%; the selected threshold was 0.475358. At that frozen threshold, its test results were 97.40% accuracy, AUC 0.9980, FAR 2.38%, FRR 4.17%, and interpolated EER 4.17%. HOG-only SVM tied its validation HTER and had a marginally higher test AUC; it was not selected based on test performance. The validation tie was resolved deterministically by feature key and algorithm, which selected combined_svm.

These results are exploratory, not evidence of production-grade biometric performance. The test cohort contains only eight identities, three genuine probes per identity, and 168 impostor claims. The ORL images are controlled, low-resolution, frontal portraits, and all six candidates were evaluated on the same test cohort as requested. The test cohort must not be reused to tune or select a future system.

## Run outputs

All experiment outputs are isolated under [the completed run directory](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/).

- Six fitted pipelines: experiments/{hog_svm,hog_random_forest,lbp_svm,lbp_random_forest,combined_svm,combined_random_forest}/model.joblib
- Per-candidate result.json, validation summary, and validation/test trial CSV files.
- Six ROC curve CSV files under roc_curves/.
- [Combined test ROC plot](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/roc_curves.png)
- [Comparison CSV](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/comparison.csv)
- [Comparison JSON](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/comparison.json)
- [ROC-AUC and accuracy comparison chart](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/comparison_chart.png)
- [Split, seeds, and software metadata](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/run_metadata.json)
- [Reference/probe allocation](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/gallery_allocation.json)
- [Sample manifest copy with SHA-256 values](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/ORL_SAMPLE_MANIFEST.csv)
- [Production preservation hashes](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/production_preservation_check.json)
- Reproducible runner: [run_orl_experiments.py](../data/experiments/orl_gallery_mean_v1/run_orl_experiments.py)

The first invocation stopped before classifier fitting because a preflight check counted 18,165 impostor candidates, a number that includes s34. The requested rule excludes s34 from every pair. The corrected eligible pool is therefore 17,971; exactly 750 were sampled. The aborted invocation contains only its input manifest and a preflight_abort.json; it contains no fitted models. The completed run above uses the corrected count.

## Dataset and participant protocol

The run revalidated the 400 manifest source hashes and re-extracted all 400 files with app.features.face_features. It reproduced 340 successful 8,110-value descriptors and 60 Haar no-face failures. No extracted or transformed samples were copied between participant partitions.

The existing deterministic split_participants function (seed 42) was used:

| Partition | Participant IDs |
|---|---|
| Training cohort | s39, s16, s9, s26, s13, s7, s24, s14, s32, s35, s29, s28, s5, s31, s19, s34, s38, s37, s33, s15, s36, s2, s30, s18 |
| Validation | s6, s3, s27, s12, s1, s23, s25, s40 |
| Final test | s20, s22, s8, s11, s4, s10, s21, s17 |

s34 had one valid descriptor and was excluded entirely from training pair construction. The fitted training cohort therefore contains 23 identities and 194 usable images. The split assignment remains 24/8/8; the separately recorded included/excluded lists make the training exclusion explicit.

For validation and test, only successfully extracted source images were eligible. With allocation seed 2026, each identity had three references and three distinct probes. Probe and reference IDs are in gallery_allocation.json; all six files per identity are unique. Each cohort generated 24 genuine trials and 168 impostor claim trials (192 total). A genuine probe was never in its own reference gallery. Each impostor claim used the claimed identity's three-reference gallery.

## Training details

The pair feature is the existing pair(a, b) representation: absolute difference, elementwise product, and cosine similarity.

| Descriptor | Profile label | Sample vector | Pair vector |
|---|---|---:|---:|
| HOG only | face_hog_v2 | 8,100 | 16,201 |
| Uniform LBP only | face_lbp_v2 | 10 | 21 |
| HOG + LBP | improved_v2 | 8,110 | 16,221 |

HOG-only and LBP-only vectors are slices of the same successful improved_v2 combined extraction: the first 8,100 values are HOG and the final 10 values are the LBP histogram. The face detector, crop, optional alignment, lighting adaptation, and resizing therefore remain the same across feature comparisons.

All 750 genuine sample pairs from the 23 included training identities were used. The remaining 17,971 eligible impostor sample pairs were enumerated as lightweight sample-index tuples; 750 were sampled without replacement using seed 74042. No pair vector or biometric sample was duplicated. Pair row order used seed 2027. Every fitted pipeline contains StandardScaler, fitted only on its 1,500 training pair rows.

The SVM is the existing RBF SVC(C=1.0, gamma="scale", probability=False, class_weight="balanced", random_state=42). The Random Forest uses 200 trees, class_weight="balanced", and random_state=42, with other scikit-learn defaults. Scores follow the existing convention: higher indicates stronger genuine-match evidence; scores are not claimed to be calibrated confidence.

Balanced training matrix memory was estimated before allocation. The largest matrix is the combined descriptor: 1,500 × 16,221 float32 values (about 97.3 MB); an approximate float64 scaler input is 194.7 MB and an SVM RBF kernel is about 18 MB. Matrices were created for one descriptor at a time and released before moving to the next. This is within the stated 16 GB RAM budget.

## Validation calibration and test results

For each candidate, the threshold minimized validation HTER (FAR + FRR) / 2; ties favored lower FAR and then the stricter boundary, following the repository helper. The test cohort was scored only after the candidate's validation threshold was selected. Test metrics use the fixed threshold, except EER, which is reported separately from the test ROC curve as a descriptive operating point.

| Features | Model | Validation AUC | Validation FAR / FRR | Validation HTER | Frozen threshold | Test trials G/I | Accuracy | Test AUC | FAR | FRR | EER | EER threshold | Test confusion matrix TN/FP/FN/TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| HOG | SVM | 0.9561 | 1.19% / 12.50% | 6.85% | 0.475531 | 24 / 168 | 97.40% | 0.9983 | 2.38% | 4.17% | 4.17% | 0.435217 | 164 / 4 / 1 / 23 |
| HOG | Random Forest | 0.8987 | 8.93% / 12.50% | 10.71% | 0.421667 | 24 / 168 | 96.35% | 0.9878 | 3.57% | 4.17% | 4.17% | 0.418333 | 162 / 6 / 1 / 23 |
| LBP | SVM | 0.8175 | 29.76% / 12.50% | 21.13% | 0.498793 | 24 / 168 | 66.15% | 0.8281 | 36.90% | 12.50% | 25.00% | 0.554991 | 106 / 62 / 3 / 21 |
| LBP | Random Forest | 0.7933 | 26.19% / 29.17% | 27.68% | 0.485000 | 24 / 168 | 76.56% | 0.8867 | 26.19% | 4.17% | 13.10% | 0.560000 | 124 / 44 / 1 / 23 |
| HOG + LBP | SVM | 0.9563 | 1.19% / 12.50% | 6.85% | 0.475358 | 24 / 168 | 97.40% | 0.9980 | 2.38% | 4.17% | 4.17% | 0.435136 | 164 / 4 / 1 / 23 |
| HOG + LBP | Random Forest | 0.9178 | 8.33% / 16.67% | 12.50% | 0.438333 | 24 / 168 | 97.92% | 0.9828 | 1.79% | 4.17% | 4.17% | 0.411667 | 165 / 3 / 1 / 23 |

All six validation score sets had more than one unique score, AUC above 0.5, and a selected threshold. Consequently, all six received the required test evaluation. Each experiment has 24 validation genuine and 168 validation impostor trials; each test has the same counts.

![Test ROC-AUC and accuracy comparison](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/comparison_chart.png)

![All six final-test ROC curves](../data/experiments/orl_gallery_mean_v1/run_20261107T160315856420Z/roc_curves.png)

ROC points for each model are saved as separate CSV files in roc_curves/. Per-trial CSV files preserve probe IDs, claimed IDs, reference IDs, the three individual reference scores, the mean score, threshold, and decision.

## Candidate selection

**Validation-selected candidate: combined HOG+LBP SVM (combined_svm).** HOG SVM and combined SVM tied on validation HTER (6.845%) and validation FAR (1.190%); the run's deterministic tie-break selected combined_svm. Combined SVM had the slightly higher validation AUC of the two (0.956349 vs. 0.956101). It and HOG SVM had identical thresholded test confusion counts: one false reject and four false accepts.

Combined Random Forest had the lowest test FAR (1.79%) and highest test accuracy (97.92%), but its validation HTER was higher (12.50%), so it was not selected. Test metrics were not used to choose the candidate. The observed differences are small and unstable at this sample size; no model is recommended for real access control.

## Reproducibility and preservation

The run records Python 3.13.3, scikit-learn 1.8.0, NumPy 2.2.4, and OpenCV 4.14.0, along with the input manifest SHA-256, all seeds, split IDs, model parameters, per-sample participant IDs, relative paths, and image SHA-256 values. Each model.joblib contains the fitted scaler/classifier and gallery_mean_v1 result metadata. All six saved pipelines were loaded back successfully for artifact inspection.

The run compared protected file hashes before and after training. They matched:

| Protected production file | SHA-256 |
|---|---|
| data/verisense.sqlite3 | 38263d0ec76bd6ad88ea5563685c9d533e753835fbf5ba0cca8e4652b96d287f |
| data/models/face_svm.joblib | fa17271c9c2a169de334c02351ceaa1d3fe1a58c969d0c8ae617aa2466f464f7 |
| data/models/face_random_forest.joblib | 1bc6d24e8e99b2558f21f32ea9344bb9cdfc6364920668c5a7221949ca24ee8d |

No production API behavior, frontend file, database record, or production model was changed. The six candidates are isolated research artifacts and are not installed as active verification models.

## Limitations

- Eight held-out identities and 24 genuine test probes provide weak uncertainty bounds; 168 impostor claims reuse those same probes and galleries and are not 168 independent subjects.
- ORL is a small, controlled, grayscale, frontal-face dataset. These results do not establish performance on modern cameras, unconstrained pose, lighting, demographics, liveness, or presentation attacks.
- Haar failed on 60/400 files. Failed samples were excluded rather than repaired, duplicated, or assigned fabricated features. The six-reference/probe sampling was drawn only from successfully extracted samples.
- Selecting and reporting six alternatives against one test cohort makes the comparison exploratory. A genuinely sealed, larger cohort is needed before one candidate can be confirmed.
- Verification accuracy is not equivalent to security. FAR, FRR, EER, subgroup behavior, attack resistance, and repeated-session performance require larger, purpose-collected evaluation data.

No result in this report should be read as deployment approval or as proof that the ORL benchmark predicts real-world authentication performance.

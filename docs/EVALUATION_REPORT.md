# VeriSense ML evaluation audit

## Status

The saved face/SVM evaluation was reproduced from its existing model artifact and the unchanged local samples. The audit found a score collapse and an EER implementation error. The evaluation code now has a participant-disjoint train/validation/test protocol, validation-only threshold selection, and interpolated EER calculation. **A new real-data evaluation is not yet possible:** the local dataset has four face participants, while the corrected protocol requires at least six (two per cohort). The old model and source samples were preserved. The corrected pipeline has not been declared validated.

## Original face/SVM results

The result in the saved artifact reproduces exactly:

| Metric | Original result |
|---|---:|
| Accuracy | 53.33% |
| AUC | 50.00% |
| FAR | 0.00% |
| FRR | 100.00% |
| EER (old implementation) | 100.00% |
| Decision threshold | 0.5 |
| Train / test participants | 2 / 2, disjoint |
| Test genuine / impostor trials | 7 / 8 (15 total) |

**Confusion matrix at 0.5** (positive means genuine match):

|  | Predicted impostor | Predicted genuine |
|---|---:|---:|
| Actual impostor | TN = 8 | FP = 0 |
| Actual genuine | FN = 7 | TP = 0 |

Every one of the 15 test trials received the same score: **0.4369010708**. All 7 genuine scores and all 8 impostor scores were tied. Thus every trial was predicted as impostor at 0.5. The score direction is correct in the saved model: `predict_proba` column for class label 1 is the genuine-pair score, so a higher score means stronger genuine-match evidence. The model has no ranking signal on these test trials (AUC 0.50).

## Corrected historical metric calculation

The prior EER implementation selected the nearest *discrete* ROC point. With all scores tied, the empirical ROC has only `(FAR=0, FRR=1)` and `(FAR=1, FRR=0)`. Both are equally distant from an equal-error point; `argmin` selected the first endpoint, yielding the erroneous 100% EER. Interpolating between the two ROC points gives an **interpolated EER of 50%**, at the tied score boundary (approximately 0.4369010708). This is an interpolated operating point, not an achievable threshold for these tied observations: either realizable decision makes all trials impostor or all trials genuine. This correction changes the reported EER calculation, not the model performance.

### ROC curve

![Original face/SVM ROC curve; diagonal means AUC 0.50](EVALUATION_ROC.svg)

| Threshold | FAR | TPR | FRR |
|---:|---:|---:|---:|
| Above 0.4369010708 | 0% | 0% | 100% |
| 0.4369010708 or lower | 100% | 100% | 0% |

### FAR/FRR by threshold

![Original face/SVM FAR and FRR by threshold](EVALUATION_FAR_FRR.svg)

The ROC and FAR/FRR points are computed from the saved classifier on the original test pairs. The stored score distribution is completely tied, so no threshold separates genuine from impostor trials.

## Audit findings

1. **Confusion matrix / trial counts:** verified above from the persisted artifact. The classifier predicted every test trial as impostor.
2. **Score orientation:** correct. The training labels set genuine pairs to `1`; the old SVM's class-1 `predict_proba` score was thresholded high-is-genuine.
3. **Threshold:** the old threshold was a hardcoded 0.5 probability, not calibrated. There was no validation cohort.
4. **Participant split:** the old two-way deterministic split kept train and test participants disjoint, and the recorded counts are 2/2. It did not reserve validation participants.
5. **Feature extraction and scaling:** enrollment/training and verification call the same modality extractor. `StandardScaler` is inside the fitted sklearn pipeline and therefore was fit on training pair rows only. The original split occurred before pair generation. These code paths showed no evaluation-participant preprocessing leakage.
6. **Pair construction:** same-user sample pairs are labeled genuine; cross-user pairs are impostor; pairs are constructed separately inside each participant cohort. The current test has 7 genuine and 8 impostor pairs.
7. **Identity association:** feature rows retain the database `user_id`. Face/voice fusion joins on both `user_id` and `session_id`. The local DB has 10 face samples across four participants, two voice samples for one participant, zero fingerprint samples, and six same-session face/voice joins for that one voice participant. Fusion cannot be evaluated across participants.
8. **Score distribution / ROC:** all test scores are exactly equal (0.4369010708); ROC is the diagonal and AUC is 0.50.
9. **EER:** the old nearest-point implementation produced 100% from an endpoint tie. Linear ROC interpolation gives 50% and is now implemented, with the interpolation reported explicitly.
10. **Small-sample SVM calibration:** the saved SVM was trained on only six pair rows and used `SVC(probability=True)`, whose internal pair-level probability calibration is unstable at this size. The revised SVM emits a monotonic sigmoid transform of its decision function; it is a bounded match score, not a calibrated probability. The validation cohort selects the threshold.

## Changes implemented

- Replaced the two-way split with deterministic, disjoint train, validation, and test participant cohorts, with at least two participants in each.
- Generate genuine/impostor pairs only after assigning participants to cohorts.
- Fit `StandardScaler` and classifier on training pairs only.
- Select among multiple thresholds using validation half-total error `(FAR + FRR) / 2`; ties prefer lower FAR and then a stricter threshold.
- Freeze that threshold before calculating test predictions and metrics.
- Calculate EER from the crossing of interpolated FAR and FRR curves, and report the approximate EER threshold and both rates.
- Return exact test genuine/impostor counts, confusion matrix, score distributions, ROC/FAR/FRR points, cohort counts, and calibration details. Persist a JSON and Markdown evaluation report with each successful model training.
- Keep compatibility with existing saved probability-based SVM artifacts. Existing artifacts and dataset files were not overwritten during this audit.

## Corrected evaluation status

The saved old model's corrected historical EER is **50%**; its other original test metrics remain Accuracy 53.33%, AUC 50.00%, FAR 0%, and FRR 100% at threshold 0.5. A validation-selected threshold and a corrected-pipeline test result **cannot be reported yet** without violating the participant split: only four participants have face samples, one has voice samples, and the corrected protocol requires at least six participants with at least two valid samples each. No threshold was selected from the old test scores, and the old artifacts were not retrained.

## What is needed for a valid rerun

Collect consented, repeated captures from at least six participants for each modality to make the three cohorts possible; substantially more participants and multiple sessions are needed for useful uncertainty estimates. For fusion, collect face and voice in matching sessions for multiple participants. Then train using the updated protocol and inspect the generated `data/reports/{modality}_{algorithm}_evaluation.{md,json}`. The final untouched test cohort must remain unchanged after threshold selection. The face descriptor (HOG/LBP), voice descriptor (MFCC summaries), and fingerprint descriptor (Gabor/LBP) are lightweight research baselines; poor generalization may require more sessions, robust alignment/quality controls, and validated modality-appropriate embeddings/matchers. Do not use this prototype for real access control.

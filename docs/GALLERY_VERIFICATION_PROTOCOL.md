# VeriSense gallery verification protocol

## Status and scope

`gallery_mean_v1` is the versioned decision protocol implemented for new model candidates. It defines how enrollment references are compared with a claimed probe, how scores are aggregated, and how the decision threshold is calibrated. The pair classifier remains the learned component; this protocol changes validation, testing, and inference so they share one gallery decision rule.

No model was trained on the local VeriSense participant data as part of this implementation. Existing model artifacts and reports remain unchanged. New training requests write unique experiment artifacts and reports; they do not replace canonical legacy files. A candidate must have discriminative validation gallery scores before it can receive a threshold or be tested. Degenerate candidates are stored as degenerate research candidates if persistence is requested, but the verification endpoint refuses them.

## Why pair-level evaluation was insufficient

Pair training creates labeled examples from two samples: same participant is genuine, different participants are impostor. That remains useful for fitting the SVM or Random Forest. However, the previous evaluation calibrated one threshold against individual pair scores while live verification scored a probe against every enrolled sample and selected the **maximum**. Those are different decisions. A maximum is more likely to find one high impostor score as the gallery grows, and the pair-level threshold did not measure that behavior.

The previous face audit also found that the SVM gave tied scores to all validation/test comparisons and that the forest accepted a held-out impostor in a diagnostic probe. Those historical findings remain in `docs/FACE_VERIFICATION_ROOT_CAUSE_AUDIT.md`. This protocol does not claim to improve biometric accuracy; a new real-data evaluation remains blocked by the small participant cohort.

## `gallery_mean_v1` decision

For a claimed participant, the service:

1. Loads the selected `gallery_mean_v1` artifact and reads its stored feature profile.
2. Extracts the new probe feature vector using that profile.
3. Loads the claimed participant's references for the requested modality. Invalid references are skipped and the remaining valid reference count is reported. If no valid references remain, verification fails with a clear error.
4. Computes one pair-classifier score for each valid reference. Classifier scores are ordered so larger values indicate stronger genuine-match evidence. SVM sigmoid scores are monotonic transforms of the decision function, not calibrated probabilities; Random Forest probabilities are also not assumed calibrated.
5. Computes the arithmetic mean of all valid reference scores:

   `aggregate_score = sum(reference_scores) / valid_reference_count`

6. Accepts exactly when `aggregate_score >= threshold`, where the threshold was selected from gallery-level validation trials.

The API response includes `decision_protocol`, `aggregation_method: "mean"`, `valid_reference_count`, `reference_sample_ids`, `reference_scores` (with session IDs), `aggregate_score`, `threshold`, `accepted`, and model compatibility metadata. No maximum-score fallback exists.

### Exact-file duplicate/replay indicator

The server compares the probe's SHA-256 bytes with stored reference-file SHA-256 values. A match returns `exact_file_replay: true` and the matching sample IDs. This is a duplicate-file/replay warning only. It does not prove that the person is physically present, that the sample is live, or that a claimed identity is genuine. No liveness or presentation-attack detector is implemented.

## Training, validation, and testing

### Training cohort

Participant-disjoint splitting is retained. The pair classifier's `StandardScaler` and selected classifier are fitted only from pair rows made from training participants. Genuine pair labels compare two distinct samples for one participant; impostor labels compare samples from different participants. Sample IDs, session IDs, and source SHA-256 values are carried into the artifact manifest.

### Validation cohort

Every validation sample is used as a probe. For its genuine claim, the reference gallery contains the other samples belonging to that participant; the probe is excluded by sample ID. For each impostor claim, the gallery contains samples from the other claimed participant. The same `score_gallery` function used by live inference scores the references and returns their arithmetic mean. Individual pair comparisons within one gallery trial are not counted as independent participants.

Validation reports the number of genuine and impostor gallery trials, score count/range/standard deviation, genuine/impostor distributions, ROC-AUC, a histogram-intersection estimate of score-distribution overlap, and (for SVM) the range of raw validation `decision_function` values. Threshold candidates are generated from the validation gallery scores; the selected boundary minimizes:

`HTER = (FAR + FRR) / 2`

Ties prefer lower FAR and then a stricter threshold. Candidate count, selected threshold, validation FAR, and validation FRR are saved.

If all validation aggregate scores are identical, no threshold is selected, `calibration_valid` is false, and the test cohort is not scored. A candidate is also considered calibration-invalid when its validation AUC is at or below 0.5, indicating no useful genuine-over-impostor ranking under this score direction. No epsilon adjustment or forced acceptance is used.

### Test cohort

Only a calibration-valid candidate proceeds to test scoring. The threshold and mean aggregation are frozen first. Test probes and claimed galleries follow exactly the same construction and probe exclusion as validation. Test participants never participate in candidate selection or threshold calibration. When preprocessing/model comparisons are invoked, each candidate is assessed on validation only; only the selected valid candidate is passed to `train`, which evaluates the sealed test cohort once.

The saved protocol records identities and image/session manifests for all splits. Multiple gallery claims share probes and references, so gallery trial counts remain dependent observations; they must not be described as independent participant counts.

## Gallery size effects

The mean uses all valid references available for that identity. The count and reference IDs are returned for every actual request and stored per evaluation trial. Different gallery sizes can change the variance and distribution of a mean score. For that reason, gallery sizes are retained in trial records and should be reported with any result. The initial controlled protocol does not silently switch to one reference, maximum, median, or a fixed top-k rule when data is missing. A future rule change requires a new protocol version and validation calibration under that exact rule.

The genuine evaluation gallery may have one reference when a participant has two samples total (after excluding the probe); zero references is a clear validation error. The live endpoint requires at least one valid stored reference. The present cohort's varying counts are a limitation, not proof that a mean threshold will generalize to larger galleries.

## Artifact versioning and compatibility

New artifacts store:

- `feature_profile`, `decision_protocol`, and `aggregation_method`;
- modality and classifier algorithm/parameters;
- train, validation, and test participant IDs;
- per-split sample ID, participant ID, session ID, SHA-256, and fusion-source manifest when applicable;
- descriptor and pair feature dimensions and the extraction configuration;
- validation and test score distributions, gallery trial counts, validation calibration diagnostics, threshold, and test metrics when test scoring was permitted;
- Python and scikit-learn versions, creation timestamp, experiment ID, and model ID.

Each experiment uses a unique model filename and unique evaluation sidecar. Existing `face_svm.joblib`, `face_random_forest.joblib`, and equivalent older artifacts are not migrated, changed, or overwritten. Artifacts without `decision_protocol: "gallery_mean_v1"` are listed as **legacy research models**. The new verification endpoints return HTTP 409 for an explicitly selected legacy artifact or when only a legacy artifact is available. They are never silently interpreted as gallery-calibrated models.

The Model Laboratory and Verify page show artifact compatibility. A gallery candidate with invalid calibration is marked **degenerate** and refused for verification. A calibration-valid newly trained artifact is shown as a gallery-calibrated candidate; its metrics remain exploratory and do not establish production validity.

## Implementation files and tests

- `backend/app/verification.py`: pair classifier fitting, sample manifest, gallery trial construction, shared mean scoring, threshold calibration, degeneracy detection, unique artifact persistence, and model compatibility checks.
- `backend/app/main.py`: sample metadata/hash collection, training API, gallery inference for individual modalities and early fusion, replay indicator, and model catalog endpoint.
- `frontend/src/components/GalleryDecision.tsx`: per-reference scores, aggregation, threshold, exact-file warning, and compatibility state.
- `frontend/src/App.tsx`: model selection, result rendering, and legacy/gallery/degenerate labels in Verify and Model Laboratory.
- `backend/tests/test_gallery_protocol.py`: synthetic mean aggregation, self-exclusion, claimed-reference identity, shared evaluation/inference scoring, participant split, hash replay, empty-gallery rejection, legacy rejection, and degenerate-SVM safeguards.

Automated tests demonstrate code semantics only. They do not establish face, voice, fingerprint, or fusion accuracy. The current face cohort contains six participants, two training identities, two validation identities, and two test identities; it is not sufficient for a reliable biometric model or a dependable operating threshold. The real dataset was not retrained or evaluated during implementation.

Implementation verification completed on 2026-11-07: the backend suite passed (**43 tests**), and the frontend production build (`tsc -b` plus Vite) passed. SHA-256 hashes of the active SQLite database, `face_svm.joblib`, and `face_random_forest.joblib` matched the pre-implementation audit snapshot; their timestamps and sizes were unchanged. Only synthetic training data was used in tests.

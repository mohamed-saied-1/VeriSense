# VeriSense face model deployment

## Deployment summary

The active face verifier is the ORL **Combined HOG + uniform LBP SVM** candidate. Its fitted pipeline is deployed as a versioned copy; the experiment artifact and prior flat production models remain preserved.

| Property | Deployed value |
|---|---|
| Model ID | `orl_face_combined_svm_run_20261107T160315856420Z` |
| Version | `1.0.0-run_20261107T160315856420Z` |
| Experiment | `run_20261107T160315856420Z` / `combined_svm` |
| Training dataset | AT&T ORL Face Database, `datasets/face/ORL/` |
| Artifact | `data/models/deployments/orl_face_combined_svm_run_20261107T160315856420Z.joblib` |
| SHA-256 | `fdc420cbd48f8d8881fd028947546b90c198547476c45d86acb7a055a9ab25a2` |
| Feature profile | `improved_v2` |
| Descriptor | HOG 8,100 + uniform LBP 10 = 8,110 values |
| Pair representation | Absolute difference + elementwise product + cosine similarity = 16,221 values |
| Estimator | `StandardScaler` + RBF `SVC(C=1.0, gamma="scale", class_weight="balanced", probability=False, random_state=42)` |
| Decision protocol | `gallery_mean_v1`; arithmetic mean of three reference scores |
| Threshold | `0.4753581686720394`, copied from the saved validation calibration |

The saved experiment reports validation AUC 0.9563 and HTER 0.0685. Its held-out ORL test report is accuracy 0.9740, AUC 0.9980, FAR 0.0238, FRR 0.0417, and EER 0.0417 on 24 genuine and 168 impostor claim trials. These small, controlled-dataset results are research measurements, not evidence of real-world reliability or deployment suitability for consequential access decisions.

## Registry and preservation

`backend/app/model_registry.py` owns the face-model catalog, active pointer, validation, activation, and rollback.

- `data/models/deployments/face_models.json` is the registry catalog. It records candidate and backup metadata, including model ID/version, artifact and source paths, artifact hash, profile, dimensions, protocol, threshold, validation/test metrics, participant split, estimator parameters, and experiment run.
- `data/models/active_face_model.json` is the active pointer. Its schema version is `1`; it contains `active_face_model_id`, `previous_face_model_id`, and update time. The file is replaced atomically after the selected candidate is reloaded and validated.
- The source artifact under `data/experiments/orl_gallery_mean_v1/.../model.joblib` is not modified. The deployment copy is SHA-256 checked against it.
- `data/models/face_svm.joblib` and `data/models/face_random_forest.joblib` remain registered with status `Backup`. They were not overwritten. Their legacy pair-level thresholds are incompatible with the gallery endpoint.

The active loader checks that the catalog entry exists, the registered file exists and matches its hash, the artifact loads, the profile and protocol are supported, the stored validation calibration is valid, and the estimator/scaler dimensions match. If any check fails, face verification returns a compatibility/service error; it does not silently fall back to a legacy model. Voice and fingerprint continue to use the previous modality model-loading path.

## Enrollment flow

Create a participant with explicit consent using `POST /api/users`, then submit four distinct face files to:

```text
POST /api/enrollment/face
multipart fields: user_id, reference_1, reference_2, reference_3, consistency_probe
```

The backend loads the active face artifact and extracts all four files with its stored `improved_v2` profile. It checks readability, image quality/detection metadata, exactly one Haar detection, descriptor size (8,110), finite values, and duplicate SHA-256 content. The first three images are scored as references against the fourth image. The score is their arithmetic mean, and the result is compared with the artifact's stored validation threshold.

If the consistency decision rejects, no submitted file is stored. If it accepts, all four files are saved: the first three are marked `enrollment_role=reference`; the fourth is marked `enrollment_role=consistency_probe`. The fourth is deliberately excluded from later verification galleries so the deployed gallery size and protocol remain the three references used in the consistency decision. Enrollment never fits or modifies the scaler/classifier. This consistency check does not prove legal identity, physical identity, liveness, or resistance to replay.

The existing single-sample endpoint remains available for other modalities and existing records. The frontend's initial face enrollment panel provides the four-file flow.

## Verification flow

Submit a claimed participant ID, `algorithm=svm`, and a face image to:

```text
POST /api/verify/face
multipart fields: user_id, algorithm, file
```

The endpoint loads the registry's active model, extracts the probe with the artifact profile, reloads valid participant face references, excludes files marked as consistency probes, skips repeated file hashes, and requires at least three valid references. It uses the first three references under the database's stable `captured_at, sample_id` order. Each pair is scored with the artifact's saved pipeline, then the mean is compared using `mean_score >= threshold`.

The response includes model ID/version/status, feature profile, gallery size, individual reference scores and IDs, aggregate/mean score, threshold, decision, reason, quality data, and an exact-file replay indicator. An exact file match is reported as a duplicate-file/replay condition; it is not liveness evidence. The numeric score is not a calibrated probability or guaranteed confidence.

If no active model is configured, the artifact is missing/corrupt/incompatible, the gallery has fewer than three usable references, or preprocessing fails, the request returns a clear error. A legacy Backup can be selected as a registry pointer for maintenance diagnosis, but the gallery endpoint rejects it with HTTP 409 rather than using its pair threshold as a gallery threshold.

## Analysis / Model Laboratory

The Model Laboratory reads the registry from `GET /api/models/face/registry` and the saved ORL experiment comparison from `GET /api/models/orl-comparison`. It presents the active model metadata, saved validation/test metrics, all six HOG/LBP/combined SVM/RF experiment rows, candidate/active/backup statuses, activation, and rollback actions. Activation requires a confirmation dialog and calls `POST /api/models/face/activate`; the backend validates the artifact before updating the active pointer. Rollback calls `POST /api/models/face/rollback` and only updates the pointer; it does not delete or overwrite artifacts.

Model status is based on the registry response, not inferred from test metrics. The Combined HOG+LBP SVM row is the validation-selected ORL candidate. A different row's stronger test metric is not used to change this selection.

## Safe activation and rollback

Activation is implemented by `activate_face_model(model_id)`:

1. Read the registered catalog entry and resolve its path under the configured data directory.
2. Verify the artifact hash and reload/validate its schema, pipeline, dimensions, protocol, profile, and threshold metadata.
3. Write a complete JSON pointer to a same-directory temporary file, flush it, and atomically replace `active_face_model.json`.
4. Keep the previous active ID in the pointer for maintenance history.

The candidate was activated after the backend suite, production frontend build, and actual-artifact API flow had passed. The active pointer currently names `orl_face_combined_svm_run_20261107T160315856420Z`.

Use the Model Laboratory's **Roll back to backup** action or call:

```text
POST /api/models/face/rollback
optional JSON: {"model_id":"backup_legacy_face_svm"}
```

Rollback changes only the pointer. Because the old model is a legacy pair-level artifact, active face verification then fails closed with HTTP 409 until a compatible gallery-calibrated candidate is activated. To restore the ORL candidate, call `POST /api/models/face/activate` with its model ID. Do not point a legacy artifact at the gallery endpoint expecting the old decision semantics to work.

## API additions

| Method and path | Purpose |
|---|---|
| `POST /api/enrollment/face` | Four-file, active-model consistency-checked face enrollment. |
| `GET /api/models/face/registry` | Return active face model and candidate/backup catalog. |
| `POST /api/models/face/activate` | Validate and atomically select a registered candidate. |
| `POST /api/models/face/rollback` | Change active pointer to a preserved backup. |
| `GET /api/models/orl-comparison` | Return saved six-experiment comparison and selected candidate ID. |
| `POST /api/verify/face` | Existing face route, now uses the active registry model and three-reference mean protocol. |

The existing `/api/samples/{modality}` and non-face verification routes retain their prior contracts.

## Verification performed

- Candidate schema/hash/profile/protocol/dimension/threshold validation passed. The deployed copy hash equals the experiment source hash above.
- Backend tests: `51 passed` (`python -m pytest -q --basetemp=..\\pytest-tmp tests` from `backend`). Test database and sample paths are isolated in temporary directories.
- Frontend production build: passed (`tsc -b` and Vite production build).
- Actual-artifact local API integration used a temporary SQLite database and temporary sample directory. Four distinct ORL `s39` images passed the consistency check with mean `0.7273136344` against threshold `0.4753581687`; three references and one excluded probe were stored in the temporary DB. A fifth distinct image then passed through `/api/verify/face`, returned gallery size 3, mean `0.7058549494`, and `ACCEPTED`. This verifies wiring on these controlled ORL images only; it is not a biometric performance estimate.
- At deployment, the production SQLite SHA-256 remained `38263d0ec76bd6ad88ea5563685c9d533e753835fbf5ba0cca8e4652b96d287f`; the legacy SVM and Random Forest hashes remained `fa17271c9c2a169de334c02351ceaa1d3fe1a58c969d0c8ae617aa2466f464f7` and `1bc6d24e8e99b2558f21f32ea9344bb9cdfc6364920668c5a7221949ca24ee8d` respectively.

## Limitations

- ORL has only 40 identities and controlled, low-resolution grayscale portraits. Its split has eight test identities; gallery trials reuse those identities and reference images.
- Haar detection failed on a portion of ORL images during the dataset audit. Enrollment requires exactly one detected face, so some otherwise readable photographs may be rejected.
- There is no liveness, spoof, replay, or presentation-attack detection. Exact-file hashing only identifies byte-identical reuse.
- The model's score is a comparison score, not a calibrated likelihood. A threshold learned on ORL may not transfer to another camera, population, capture environment, or acquisition protocol.
- The app remains a local research prototype. Do not use ORL results as production security assurance or legal identity proof.

# VeriSense dataset and model-artifact consistency audit

**Audit date:** 2026-11-07
**Scope:** Read-only inspection of this workspace's configuration, SQLite files, model artifacts, and saved evaluation reports. No enrollment, deletion, training, test evaluation, or model-writing endpoint was invoked. The database was queried with SQLite `mode=ro`; model artifacts were loaded to inspect their saved metadata and estimator configuration.

## Executive findings

The discrepancy in the request describes an earlier view of the data, not the last state observed in this audit. Earlier project documentation recorded four participants (`111`, `2`, `3`, `4`) and 12 samples. The current database file in this workspace now contains **six participants and 22 samples**, including participants `5` and `6` and their face samples. Both current face artifacts also have newer modification times and report 21 test pairs, consistent with the current sample counts.

There was an unexpected change while this audit was in progress. The initial model-file listing showed smaller artifact sizes and the first artifact metadata read showed 15 test pairs. A later read-only database query found the six-participant/22-sample state, and a subsequent artifact read found larger files and 21 test pairs. The SVM and Random Forest artifacts and their JSON reports were modified at approximately 12:55–12:56 UTC, after participants `5` and `6` were enrolled and their face samples were recorded. I did not issue a write or training command. Process inspection was denied by the operating system, so this audit cannot attribute those changes to a process or person.

The final observed artifacts are internally consistent with the final observed database and report sidecars. This is not proof of complete provenance: the artifacts do not store the source sample IDs, source database hash, code revision, or a full preprocessing-configuration hash.

## 1. Active paths and environment

`backend/app/config.py` computes `ROOT` from the location of that file and sets `DATA_DIR` to `Path(os.getenv("VERISENSE_DATA_DIR", ROOT / "data")).resolve()`. `SAMPLE_DIR`, `MODEL_DIR`, and `DB_PATH` are children of that one directory.

In the current PowerShell environment, `VERISENSE_DATA_DIR` was **unset**. With this workspace at `C:\Users\moham\Downloads\VeriSense`, the configured default paths are:

| Purpose | Inspected path |
|---|---|
| Project root | `C:\Users\moham\Downloads\VeriSense` |
| Database | `C:\Users\moham\Downloads\VeriSense\data\verisense.sqlite3` |
| Biometric sample files | `C:\Users\moham\Downloads\VeriSense\data\samples` |
| Model artifacts | `C:\Users\moham\Downloads\VeriSense\data\models` |
| Evaluation report sidecars | `C:\Users\moham\Downloads\VeriSense\data\reports` |

The only data-path override found in application code is `VERISENSE_DATA_DIR`. `VERISENSE_ALLOWED_ORIGINS` affects CORS, not storage. `VITE_API_URL` affects the frontend API URL, not backend storage. The root `.env.example` contains `VERISENSE_DATA_DIR=./backend/data`, but the backend code does not load `.env` or `.env.example`; it only reads process environment variables. No root `.env` file was present. If an external launcher manually exports that example value, its resolved path depends on the launcher working directory; from the project root it would resolve to `C:\Users\moham\Downloads\VeriSense\backend\data`, which is absent in this workspace.

The Python process serving the app, if one is running, could have a different environment than this PowerShell session. An attempt to inspect process command lines failed with OS `Access denied`, so the separate server process environment could not be independently confirmed. The paths above are the exact paths of the database and artifacts inspected, and are the paths the current shell would use with the repository default.

## 2. Search for alternate data snapshots

The project-wide search found one SQLite database: `data/verisense.sqlite3`. No second SQLite database, `.db`, backup database, or project-local backup/archive data directory was found. `backend/data` does not exist. The project root contains the expected `backend`, `data`, `docs`, and `frontend` directories. No `.git` directory was present, so Git history could not establish when records or artifacts were changed.

This search was limited to the current VeriSense workspace. No unrelated directories or other project copies outside the workspace were searched. The saved artifacts contain no absolute source-data path or project identifier, so their original creation location cannot be proven from artifact contents alone.

## 3. Current database contents

The only database inspected was opened read-only. It contains `participants`, `samples`, and `attempts` tables. The current participant and sample rows are:

| Participant ID | Face samples | Voice samples | Fingerprint samples |
|---|---:|---:|---:|
| `111` | 5 | 2 | 0 |
| `2` | 2 | 0 | 0 |
| `3` | 2 | 0 | 0 |
| `4` | 2 | 0 | 0 |
| `5` | 5 | 0 | 0 |
| `6` | 4 | 0 | 0 |
| **Total** | **20** | **2** | **0** |

The database has 22 sample rows. Participants `5` and `6` have current enrollment timestamps of `2026-11-07T12:35:05Z` and `2026-11-07T12:37:23Z`. Their face samples were recorded from approximately `12:36:38Z` through `12:39:09Z`. The most recent sample row is a face sample for participant `111`, recorded at `12:55:42Z`.

Earlier documentation in `docs/PREPROCESSING_PIPELINES.md` recorded a point-in-time audit with four participants and 12 samples: `111` (4 face, 2 voice), and `2`, `3`, `4` (2 face each). That is consistent with a prior database snapshot before participants `5` and `6` and their samples were present. The live project state has since changed; the earlier report should be understood as a historical snapshot, not the current database inventory.

## 4. Current artifacts and saved metadata

The inspected model paths are:

- `C:\Users\moham\Downloads\VeriSense\data\models\face_svm.joblib`
- `C:\Users\moham\Downloads\VeriSense\data\models\face_random_forest.joblib`

Both artifacts contain the keys `model`, `threshold`, `result`, `feature_profile`, and `participants`. For both, the top-level profile is `improved_v2`, the profile in `result` is also `improved_v2`, and the top-level threshold equals the threshold in the result. The stored split IDs are:

- Training: `4`, `3`
- Validation: `6`, `5`
- Test: `2`, `111`

### Extractor and dimensions

The model input profile is `improved_v2` face extraction. It produces the combined **8,110-value** descriptor: HOG (8,100 values; 9 orientations, 8×8-pixel cells, 2×2-cell blocks, L2-Hys) plus uniform LBP (10-bin histogram; 8 neighbors, radius 1). Pair construction concatenates absolute feature differences, elementwise products, and cosine similarity, resulting in **16,221 values**. The saved pipeline has a `StandardScaler` with `n_features_in_ = 16221`, followed by the classifier. The scaler is fitted during training by the pipeline; its saved parameters are part of each artifact.

### Artifact results

| Artifact | Algorithm and stored parameters | Train / validation / test pairs | Test genuine / impostor | Threshold | Stored test metrics (accuracy / AUC / FAR / FRR / EER) |
|---|---|---:|---:|---:|---|
| `face_svm.joblib` | SVC: RBF, `C=1.0`, `gamma=scale`, balanced class weights, `probability=False`, `random_state=42`; preceded by `StandardScaler` | 6 / 36 / 21 | 11 / 10 | `0.4274806616519291` | 0.4762 / 0.5000 / 0.0000 / 1.0000 / 0.5000 |
| `face_random_forest.joblib` | Random Forest: 200 trees, balanced class weights, `random_state=42`; scikit-learn defaults for other estimator parameters; preceded by `StandardScaler` | 6 / 36 / 21 | 11 / 10 | `0.425` | 0.6190 / 0.6318 / 0.3000 / 0.4545 / 0.4186 |

The SVM test confusion matrix is TN=10, FP=0, FN=11, TP=0; it predicts every test trial as impostor. The Random Forest test confusion matrix is TN=7, FP=3, FN=5, TP=6. The evaluation has only two held-out participants. Pair trials reuse the same people and samples, so the 21 trials are not 21 independent participants; these metrics are exploratory and should not be treated as a reliable deployment estimate.

The sidecar evaluation files are `data/reports/face_svm_evaluation.json` and `data/reports/face_random_forest_evaluation.json` (Markdown summaries are also present). At the final read, selected profile, algorithm, threshold, pair/trial counts, test metrics, and confusion matrix matched the corresponding artifact `result` values exactly.

## 5. Timestamps and observed changes

Filesystem times shown below are from the current host; UTC is included to avoid timezone ambiguity.

| File | Creation time (local) | Last write (local) | Last write (UTC) | Final size |
|---|---|---|---|---:|
| `data/verisense.sqlite3` | 2026-11-06 15:56:44 | 2026-11-07 14:56:43 | 2026-11-07 12:56:43Z | 40,960 bytes |
| `data/models/face_svm.joblib` | 2026-11-06 18:49:34 | 2026-11-07 14:55:57 | 2026-11-07 12:55:57Z | 1,171,897 bytes |
| `data/models/face_random_forest.joblib` | 2026-11-06 18:49:45 | 2026-11-07 14:56:03 | 2026-11-07 12:56:03Z | 518,790 bytes |
| `data/reports/face_svm_evaluation.json` | 2026-11-07 14:39:23 | 2026-11-07 14:55:57 | 2026-11-07 12:55:57Z | 2,527 bytes |
| `data/reports/face_random_forest_evaluation.json` | 2026-11-07 14:39:41 | 2026-11-07 14:56:03 | 2026-11-07 12:56:03Z | 3,614 bytes |

At the first artifact listing during this audit, the SVM and Random Forest files were 1,171,843 and 518,556 bytes, last written at 12:46:04Z and 12:44:54Z. A later listing showed the same sizes but later times, 12:51:01Z and 12:51:10Z; the first artifact metadata read at that stage showed 15 test pairs (7 genuine, 8 impostor). At the final read, the artifacts were larger, their last-write times were later, and they contained 21 test pairs (11 genuine, 10 impostor). The database also changed during that interval: its mtime advanced, and the later read exposed the 10 additional participant/sample rows. The current artifact pair counts exactly match the current participant sample counts under the saved split:

- Training IDs `3` and `4`: 2 face samples each → 6 total pairs.
- Validation IDs `5` and `6`: 5 and 4 face samples → 36 total pairs.
- Test IDs `2` and `111`: 2 and 5 face samples → 21 total pairs.

This is evidence that the **final artifacts/results are aligned with the final observed database counts** and were refreshed after the newly enrolled participants and latest test-participant sample were recorded. It does not identify who or what performed the writes. I performed no operation that trains or saves these models; all database access in this audit was read-only. Because a concurrent writer could not be inspected, the audit records the final observed state and the mid-audit change rather than claiming a fully controlled snapshot.

Final snapshot SHA-256 values: database `171dfc3a0c6b5157a4390ee5366f3daab8fec4550c2eb4a84b782d87b9edd145`; SVM artifact `fa17271c9c2a169de334c02351ceaa1d3fe1a58c969d0c8ae617aa2466f464f7`; Random Forest artifact `1bc6d24e8e99b2558f21f32ea9344bb9cdfc6364920668c5a7221949ca24ee8d`.

## 6. `delete_user` behavior and the earlier mismatch

In `backend/app/main.py`, `delete_user` removes the participant's attempt rows and participant row inside a database transaction, which commits when the `connect()` context exits. It then unlinks the participant's sample files. If the participant row was actually deleted, it iterates over `MODEL_DIR.glob("*.joblib")` and deletes **every** joblib artifact, regardless of modality. If no participant row was deleted, it raises 404 before entering the artifact-removal loop. The endpoint does not remove JSON/Markdown evaluation reports in `data/reports`, so stale sidecars can remain after model artifacts are removed.

There is also a failure window: sample-file unlinking happens **before** the model-artifact invalidation loop and is not wrapped in error handling. If unlinking a sample raises an OS error, the participant/database deletion has already committed, the request can fail, and execution never reaches model cleanup. In that case artifacts can remain even though the participant is gone. This is a concrete code path that can explain the originally observed mismatch without assuming the artifact was copied; whether it happened cannot be confirmed because there is no deletion event log.

Therefore, if participants `5` and `6` had been removed through this exact handler and all sample-file unlinks completed, the `.joblib` files should also have been removed. Their presence in the earlier four-participant snapshot means at least one of these applies: sample-file unlinking failed after the participant delete committed; deletion bypassed this handler or used a different code version/data path; the database was replaced/restored independently; the artifacts were copied or regenerated afterward; or another concurrent process changed the state. The repository has no Git history or audit log to distinguish those possibilities.

The current database now contains participants `5` and `6` again, and the current model modification times follow their enrollment and sample timestamps. That timing is consistent with a later model save after those records existed, but it is not proof that the current handler was used for an earlier deletion or that the same precise sample-file set was used.

## 7. Provenance, trust, reproduction, and use

### Consistency

At the final inspection, both artifacts and their sidecar reports agree on `improved_v2`, the thresholds, split IDs, pair counts, and saved test results. Every split participant (`2`, `3`, `4`, `5`, `6`, `111`) exists in the current database. The sample counts in the database produce the exact stored train/validation/test pair counts. Thus the original “validation IDs missing” condition is **not present in the final observed snapshot**; it was present in the earlier four-participant snapshot.

### Provenance and reproducibility

The saved split has participant IDs but does not include sample IDs, per-split raw-sample hashes, a database snapshot hash, extractor-code revision, Python/library versions, or a training timestamp embedded in the artifact. The filesystem hashes and times in this report identify the files inspected, but they do not bind the model to a precise source sample manifest. The final pair counts align exactly with current database counts, but exact independent reproduction of the saved numerical results cannot be guaranteed from the artifact metadata alone. No model was retrained as part of this investigation.

### Verification use

The current artifacts are technically loadable by the application's verification path, and the stored `improved_v2` profile directs inference to the matching extractor. This supports local research/prototype verification. It does **not** establish that the models are safe or reliable for real access-control decisions. The SVM produces AUC 0.50 and rejects all current held-out trials at its saved threshold; the Random Forest has only 21 test pairs from two participants and has substantial FAR/FRR. Both results are too small and weak to support production or scientific generalization claims.

## Conclusion

The earlier discrepancy cannot be explained by the current successful `delete_user` flow alone: that flow removes all model artifacts when it deletes a participant. The current observed database now includes IDs `5` and `6`, and the current artifacts/reports were modified later and match the six-participant split and 21-test-pair counts. A state change occurred during the audit, but its source could not be identified because process inspection was denied and no audit trail or Git history exists.

The saved models and reports are **internally consistent and technically usable for local experiments in the final observed state**, but their provenance is not fully reproducible, and their evaluation results should not be trusted as reliable biometric performance estimates. No data was repaired, removed, reconstructed, or fabricated.

# DeepPrint integration and security test report

**Run date:** 2026-11-16
**Mode:** local academic Demo Mode
**Model:** frozen `DeepPrint_TexMinu_512` encoder + validation-trained RBF SVM
**Production threshold:** unchanged at `-0.26239420896066934`
**Production readiness:** `false`

## Scope and preservation

This campaign tested the existing DeepPrint implementation and its real API
with the local checkpoint, trained SVM, and U.are.U images. Every API
integration run used a temporary SQLite database and temporary private-gallery
directory. The real production database and existing user galleries were not
used. The pretrained encoder and SVM were not changed or retrained.

SHA-256 checks still match the package manifest:

| Artifact | SHA-256 |
|---|---|
| Official pretrained checkpoint | `2683a04427bacd54adc00cfdc97474625b1e11e5a9e6672c5129f033018f8a28` |
| Trained SVM | `8507111bc2902b9bee46e7e3f3a34c5ec2e3e46ff83e9364f39b2583a5a01e0c` |

The threshold and decision configuration were not changed. The backend remains
`DEMO_MODE_READY` with `production_ready=false`. Checkpoint-specific use terms
and dataset-specific use terms remain unresolved.

## Data and split

The real U.are.U archive has 7 documented people, 65 person/finger identities,
and 520 readable impressions (8 per finger). The saved split is by person:

| Partition | People | Finger identities | Images available |
|---|---:|---:|---:|
| Train | 4 | 35 | 280 |
| Validation | 1 | 10 | 80 |
| Test | 2 | 20 | 160 |

The test protocol uses four gallery references and four query impressions per
finger. It produced 80 genuine and 400 impostor claims. The impostor claims
reuse a small number of people and galleries and are correlated. These counts
are trial counts, not independent biometric subjects.

## Test summary

| Run | Result |
|---|---|
| Focused DeepPrint backend suite | **16 passed** |
| Real-image API campaign | Completed using the frozen checkpoint and actual SVM; scenarios detailed below |
| Face/gallery/legacy minutiae regression selection | **38 passed** |
| Full backend suite | 174 collected; **63 passed before the run stalled** in existing `test_voice_feature_dimension_and_finite` under Python 3.13. No assertion failure was reported before it stalled. The run was stopped; 110 tests had not started. |
| Separate Voice regression selection | Did not complete within the run window; no pass is claimed. |
| Frontend TypeScript and Vite production build | **Passed** (`npm run build`) |

The full backend result is incomplete. The stall is in the existing voice
feature preprocessing path, outside DeepPrint. The campaign did not skip or
reinterpret it as a pass.

## Real API scenarios A–F

The selected API trials were taken from the saved person-disjoint test
allocation. The campaign checked that each claim had exactly four distinct
references, no query/reference overlap, references from the claimed finger,
and a ground-truth label matching the documented dataset identity. API scores
and decisions matched the saved test trial rows at the unchanged threshold.

| Scenario | Actual input | Score / threshold | Decision | Expected | Result |
|---|---|---|---|---|---|
| A — same finger | Person `013`, finger `013::1`; 4 distinct references and a separate held-out probe | `-1.221584 / -0.262394` | `REJECTED` | Genuine should be accepted at this operating point | **FAIL: false rejection.** The API used the correct frozen SVM score and threshold. |
| B — different finger, same person | Actual `013::1`, claimed `013::9`; four references from the claimed finger | `-1.623930 / -0.262394` | `REJECTED` | Reject impostor claim | **PASS** |
| C — different person | Actual person `013`, claimed person/finger `027::1`; four claimed-gallery references | `-0.963584 / -0.262394` | `REJECTED` | Reject impostor claim | **PASS** |
| D — invalid images | Empty, corrupt bytes, unsupported bytes, invalid TIFF, 32×32 image, and 160×40 image | No score produced | HTTP 422; none accepted | Safe error and unchanged gallery | **PASS.** The saved gallery path and bytes were unchanged. RGB PNG conversion of the actual query decoded as grayscale and returned the same `REJECTED` score. |
| E — replacement and rollback | Invalid duplicate replacement; injected storage failure; then valid 4-image replacement | Not a verification score | Old gallery retained for both failures; valid replacement swapped to a new UUID path | No partial or mixed gallery | **PASS.** Temporary partial files were absent; the superseded gallery file was removed only after successful database commit. |
| F — participant selection | Unknown ID and selected participant IDs | Not applicable | Unknown participant returns 404 | Selection must not be mistaken for authentication | **BLOCKED for secure actor binding.** The API has no authenticated actor/session; a caller can submit another known participant ID. This remains an explicitly labeled Demo Mode limitation. |

Scenario A's false rejection is important: successful wiring does not mean
reliable same-finger verification. The campaign did not add a fake identity
check or call participant selection authentication.

### Invalid input details

| Input | HTTP | Response code | Accepted? |
|---|---:|---|---|
| Empty upload | 422 | `INVALID_IMAGE` | No |
| Corrupted bytes | 422 | `RECAPTURE_REQUIRED` | No |
| Unsupported/non-image bytes | 422 | `RECAPTURE_REQUIRED` | No |
| Truncated TIFF | 422 | `RECAPTURE_REQUIRED` | No |
| 32×32 image | 422 | `RECAPTURE_REQUIRED` | No |
| 160×40 image | 422 | `RECAPTURE_REQUIRED` | No |

The backend converts color uploads to grayscale before applying the existing
minimum-dimension and contrast checks. No uploaded image bytes were found in
the stored feature-only gallery file. Temporary campaign files were removed
when the run ended.

## Fixed-threshold precision and recall

Precision is `TP / (TP + FP)`; recall is `TP / (TP + FN)`. These are derived
from saved decisions at the existing fixed threshold. They are not a new
threshold search.

| Partition | Genuine / impostor trials | Precision | Recall | FAR | FRR | HTER | EER | ROC-AUC | Accuracy | Balanced accuracy | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Validation | 40 / 200 | 55.00% | 82.50% | 13.50% | 17.50% | 15.50% | 17.25% | 0.8868 | 85.83% | 84.50% | 173 / 27 / 7 / 33 |
| Held-out test | 80 / 400 | 49.18% | 75.00% | 15.50% | 25.00% | 20.25% | 22.38% | 0.8455 | 82.92% | 79.75% | 338 / 62 / 20 / 60 |

Test genuine scores ranged from `-1.444454` to `1.399073`; impostor scores
ranged from `-2.359970` to `0.768825`, so the score distributions overlap.
Test average precision was 0.6354. At this threshold, fewer than half of the
accepted test claims were genuine under the archive's 1:5 genuine-to-impostor
claim mix. Recall was 75%. This threshold/model does not provide an acceptable
security guarantee. Precision depends on the trial mix and these claims are
correlated, so the values must not be generalized to a deployment population.

The current task prohibited changing the classifier or threshold. Therefore
precision and recall were measured and the false rejection/false acceptance
trade-off reported; no model-performance improvement is claimed. A legitimate
future improvement requires a larger, licensed, representative dataset and a
new validation-only model/calibration study followed by a genuinely untouched
test cohort.

## Scenario G — regression and readiness

- The focused DeepPrint tests cover frozen-package status, API behavior,
  feature-only storage, duplicate/reference validation, replacement
  preservation, and migration of the legacy `[0,1]` threshold check. All 16
  passed.
- The independent face/gallery/legacy minutiae selection passed 38 tests.
- The full backend suite reached the existing voice MFCC preprocessing test
  and did not complete. Separate Voice tests also did not finish in the run
  window. Face and Voice configurations were not modified.
- The frontend build passed; the DeepPrint UI still uses four reference slots,
  separate probe selection, actual API response decisions, duplicate checks,
  and explicit Demo Mode messaging. No UI redesign was made.
- Galleries use hashed per-user directories and metadata-owner checks, but
  `user_id` comes from the browser. This isolates files by selected ID; it does
  not authenticate the person selecting that ID.
- A successful replacement writes a new UUID-named feature file, commits the
  database pointer, then deletes the old file. There is no numeric gallery
  version field. Validation or storage failure preserves the old pointer/file.

`DEMO_MODE_READY` means the local encoder and SVM artifacts load and the demo
API can score. It does not mean production readiness, sufficient research
quality, resolved model licensing, or authenticated identity. The model
remains frozen and `production_ready=false`.

## Files changed for this campaign

- `backend/app/api/routes/fingerprint_deepprint.py`: preserve specific upload
  validation errors, log storage failures without exposing details to clients,
  and remove an old gallery file only after a successful replacement commit.
- `backend/app/sqlite_storage.py`: transactionally migrate the DeepPrint table
  away from the obsolete `[0,1]` constraint because the saved SVM margin
  threshold is negative; all existing gallery rows are copied.
- `backend/tests/test_deepprint_fingerprint.py`: test negative-threshold
  migration/row preservation, clear invalid upload errors, injected write
  failure preservation, and successful replacement cleanup.
- `backend/scripts/deepprint_integration_campaign.py`: reproducible real-model
  API campaign using test-partition U.are.U files and temporary storage.
- `docs/FINGERPRINT_VERIFICATION_INTEGRATION.md`: integration status and
  preservation notes.
- `docs/DEEPPRINT_INTEGRATION_SECURITY_TEST_REPORT.md`: this report.

The checkpoint, SVM artifact, their hashes, threshold, model configuration,
Face/Voice/Whisper modules, legacy minutiae implementation, and frontend source
were not modified.

# VeriSense Face + ECAPA Early Fusion (Research)

## Status and preservation

This is an additive research module. It uses CREMA-D and a separate, local
artifact package; its endpoints do not write to the application SQLite
database, alter participant records, authorize application actions, or replace
any face, voice, Whisper, or fingerprint model. The response and model
configuration explicitly retain `research_mode=true` and
`production_ready=false`.

The project root did not expose a Git working tree or a usable `git` command
during this task, so a pre-change Git status could not be recorded. Changes
were kept to the new Early Fusion implementation and its additive router and
navigation registration.

## Dataset audit

The audit verified the approved CREMA-D 1 GB plan and split without redownloading
or changing either. It checked the selected actors, exact video/audio stems,
source sizes and hashes, and preserved the 22/5/5 train/validation/test actor
assignment (seed `20261119`). The approved set has 2,617 paired media stems.

Each video was sampled at five positions. Valid sampled faces were processed
with the existing `improved_v2` implementation in `backend/app/features.py`;
the per-clip face descriptor is the arithmetic mean of available frame
descriptors (8,110 values). WAV files were passed to the existing frozen
SpeechBrain ECAPA runtime via the isolated `.venv-ecapa` environment, producing
192-value embeddings. The ECAPA checkpoint was not changed. Media without
valid outputs is excluded rather than imputed.

Audit run `run_20261119_initial` found 2,616 video face-extraction successes
and one failure; ECAPA succeeded for 2,096 of 2,617 recordings and failed for
521 (517 too short after the existing trim policy, three quality failures, one
digital-silence failure). The resulting exact-stem paired feature set has 2,096
samples: 1,444 train, 301 validation, and 351 test. All original actors remain
eligible (22/5/5); each has at least five usable paired samples. The audit and
features are in:

- `data/experiments/early_fusion_cremad/quality/run_20261119_initial/audit.json`
- `data/experiments/early_fusion_cremad/features/run_20261119_initial/paired_features.npz`

Feature-cache SHA-256:
`2be1905228eb7b9e107c48b5ad6ab3697154251908498fbab18e7d295575a48c`.
The audit records the original plan/split hashes, source-media hashes, face
extractor version, ECAPA package/checkpoint hashes, actor IDs, stems, splits,
and per-sample processing status. It does not include raw media.

## Training protocol

`backend/scripts/train_cremad_early_fusion.py` trains exactly one binary model:
an RBF SVC (`C=1`, `gamma=scale`, `class_weight=balanced`). Four distinct
same-stem references are deterministically assigned to each identity. The
face template is the arithmetic mean of its four clip descriptors. The voice
template is the normalized mean of the four ECAPA vectors, using the existing
voice convention. Probes are separate from references.

For a probe/template pair, each modality contributes absolute difference,
elementwise product, and cosine similarity. This produces 16,221 Face pair
values and 385 Voice pair values (192 dimensions each), for a 16,606-value
concatenated vector. Separate `StandardScaler`s are fit on training pairs
only, then their transformed blocks are concatenated in Face-then-Voice order.
The SVM is fit on training identities only. Validation identities select the
threshold by minimum HTER, then FAR, FRR, and threshold ascending. Test
identities do not participate in fitting or threshold selection.

The held-out test set contains five people. Its same-cohort impostor trials are
correlated because the same small set of identity templates and probes recur.
The trial count therefore does not represent thousands of independent
subjects and must not be interpreted as a production error-rate estimate.

## Results for the saved run

The validation-selected threshold is **0.26491116067094356** on positive SVC
decision scores (`score >= threshold` accepts).

| Split | Actors | Genuine / impostor | Accuracy | Balanced accuracy | Precision | Recall | FAR | FRR | HTER | EER | ROC-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Validation | 5 | 281 / 1,124 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1,124 / 0 / 0 / 281 |
| Test, frozen threshold | 5 | 331 / 1,324 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1,324 / 0 / 0 / 331 |

These are the actual metrics from this small, exploratory dataset and saved
trial protocol. Perfect observed separation does not establish generalization:
there are only five identities in validation and five in test, and repeated
claims share participants, references, and probes. A substantially larger,
representative, independently collected cohort is needed before conclusions
about real-user performance. The test threshold was not retuned.

## Model package and integrity

The trained research package is
`backend/ml_artifacts/VeriSense_EarlyFusion_CREMAD/`. It contains the single
SVC, two pair-block scalers, model configuration, evaluation metrics, and
`checksums.json`. The SVC SHA-256 is
`71bec3ce9185ab231519e38de8b38bcea6def98ef749bcd6e8f54c0cb89a28af`.
The complete package checksum manifest is
`583bb12f19e4f7b2a5f30b19c276daf472dd74e6c8e8850e19711715b4065299`.
The package configuration records the dataset plan/split/cache hashes and
frozen ECAPA encoder hash. Service startup checks artifact hashes, dimensions,
and configuration and fails closed when the package is absent or invalid.

## API and UI

Additive endpoints:

- `GET /api/early-fusion/status` — actual artifact, extractor and dimensions
  readiness, threshold, and research-only status.
- `POST /api/early-fusion/enroll` — four ordered, consented Face+Voice pairs;
  creates a temporary research gallery and returns an opaque research session
  ID.
- `POST /api/early-fusion/verify` — a separate Face probe and Voice probe;
  returns the actual classifier score and threshold decision.

Research galleries are held in the service's dedicated research storage, not
the production participant database. They are not production authentication
credentials. The new frontend page is **Early Fusion** under Model Lab and
displays real service status, paired references, consent, a separate probe,
and actual API results. No raw probe media or embedding is returned to the UI.

## Reproduction and local startup

From the repository root, using the project's backend environment with the
backend requirements installed, start the API:

```powershell
python -m uvicorn app.main:app --app-dir backend --reload
```

The service invokes the existing dedicated `.venv-ecapa` interpreter for
embedding extraction. Do not replace that environment's ECAPA or sklearn
package versions. Start the frontend in another PowerShell window:

```powershell
Set-Location frontend
npm run dev
```

To reproduce extraction/audit and training for a new run ID, first ensure the
approved media is already materialized, then run from the repository root:

```powershell
python backend/scripts/audit_cremad_early_fusion.py --run-id <new-run-id>
python backend/scripts/train_cremad_early_fusion.py `
  --feature-dir data/experiments/early_fusion_cremad/features/<new-run-id> `
  --audit data/experiments/early_fusion_cremad/quality/<new-run-id>/audit.json `
  --run-id <new-run-id>
```

Outputs are unique by run ID and refuse to overwrite an existing run/package.
The training script is research tooling; it is not called by enrollment or
application startup.

## Verification performed

- Real audit and extraction completed on the materialized CREMA-D videos and
  WAVs; not a synthetic biometric run.
- One real SVM training run completed using the saved, identity-disjoint
  22/5/5 split.
- Real API smoke script enrolled four real reference video/audio pairs in a
  temporary research gallery, then made one same-actor and one different-actor
  API verification request. Actual scores were `1.4383473180902953` (ACCEPT)
  and `-1.058719476835077` (REJECT), respectively, at the frozen threshold.
  Temporary gallery storage was removed after the smoke test; this was not a
  new benchmark cohort.
- Focused Early Fusion tests: **7 passed**.
- Python compilation check for new scripts/service/routes: passed.
- Frontend `npm run build`: passed (TypeScript and Vite; 2,497 modules
  transformed).
- Full backend suite was attempted but interrupted after it stopped reporting
  progress during a legacy voice feature extraction test. An isolated run of
  `test_feature_extraction.py` passed its first eight face tests and stalled
  at the existing synthetic legacy-voice feature test; it was stopped. The
  complete suite is therefore **not reported as passing**. The new module's
  focused test result and real-media/API checks above completed independently.

No production database or existing model artifact was used for training or
API smoke storage. No existing model, threshold, enrollment flow, or route was
changed in behavior. The Early Fusion model remains research-only and is not
evidence of production biometric security.

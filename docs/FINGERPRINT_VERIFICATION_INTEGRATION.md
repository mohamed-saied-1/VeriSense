# DeepPrint fingerprint verification integration

## Current status

The independent DeepPrint route and Fingerprint Lab now perform real local
inference in **academic Demo Mode**. The pretrained encoder is frozen; only a
separate classical SVM verifier was trained. This is an exploratory result,
not a production biometric deployment. The existing Gabor/minutiae module,
Face, ECAPA Voice, and Whisper Command paths were left unchanged.

The application uses the current selected participant UI to choose a gallery.
The backend keeps each gallery in a separate file and database row, but this
project does not provide a generic authenticated fingerprint-account session.
A browser-supplied participant ID is therefore not secure authentication, and
the screen/API explicitly label the workflow Demo Mode. Do not use it for
consequential access decisions. Production support needs a server-authenticated
owner identity and authorization policy.

## Official pretrained encoder and runtime

- Official source: [fixed-length fingerprint extractors](https://github.com/tim-rohwedder/fixed-length-fingerprint-extractors), pinned at commit
  `7accfca1f33b9b42bfd220e43cd5bc13b4a7fa13`.
- The repository is licensed LGPL-3.0. The separately hosted checkpoint is
  linked from the [official Drive folder](https://drive.google.com/drive/folders/1vV2skXApZMhqWTlF2j_qgXDxRYan5U1f?usp=drive_link).
- Checkpoint: `best_model.pyt`, 875,770,140 bytes (835.2 MiB), SHA-256
  `2683a04427bacd54adc00cfdc97474625b1e11e5a9e6672c5129f033018f8a28`.
- The Drive listing did not provide checkpoint-specific terms. Do not
  redistribute these weights or interpret their availability as a license.
- Strict loading into the pinned `DeepPrint_TexMinu` implementation succeeded
  with 8,000 training-class logits and no missing/unexpected state keys. The
  encoder is in evaluation mode; all weights have `requires_grad=False`.
- The actual output is 512 values: independently L2-normalized 256-value
  texture and 256-value minutiae branches. A real sample produced finite
  vectors of those dimensions. Pair features are absolute difference,
  elementwise product, and cosine similarity: `2*512+1 = 1,025` values.
- Preprocessing is the upstream generic image path: grayscale, scale to
  `[0,1]`, center-pad to square with zero fill, then antialiased resize to
  299×299. `DeepPrint_TexMinu` has no localization network. The upstream
  batch-one `squeeze()` behavior is accommodated by duplicating the tensor in
  inference and retaining one output; model weights and forward code are not
  modified.
- The checkpoint and locally trained SVM binaries are intentionally excluded
  from Git. Their verified local paths are under
  `backend/ml_artifacts/VeriSense_Fingerprint/`.

## Dataset and experiment

The [Neurotechnology U.are.U sample archive](https://www.neurotechnology.com/download/UareU_sample_DB.zip)
was downloaded locally to the ignored `data/experiments/fingerprint/raw/`
directory. It is 59,671,809 bytes with SHA-256
`fe141d8311853843405fabe6aed265e588366792a68913cad32dc92ba8f2043d`. Its
README defines the filename fields as person ID, finger ID, and impression
number; labels were derived only after checking that documentation. Inventory
found 520 readable TIFF images, 7 people, 65 person/finger identities, 8
impressions per finger, and no exact duplicate files. The download page gives
scanner/acquisition information but no dataset-specific research-use license
was located. These use terms remain unresolved.

The pinned official encoder processed all 520 images sequentially: 520
successes, 0 extraction failures, finite 512-dimensional embeddings. The
embedding cache and source-hash manifest are under the ignored experiment
directory `data/experiments/fingerprint/deepprint_uareu_20261112T102548Z/`.

The identity partition is by person, preventing a person's fingers from
crossing partitions: training persons `057, 012, 017, 022` (35 fingers),
validation person `076` (10 fingers), and test persons `027, 013` (20 fingers).
Seed: `20261112`. This is an independent person split, but its validation
cohort has only one person and its test cohort only two; all results are
exploratory. Multiple impostor claims reuse identities/galleries and are
correlated.

The trainer compared arithmetic mean, normalized mean, and medoid four-reference
templates with Linear and RBF SVC candidates. It constructed genuine/impostor
pairs from the curated labels, selected by validation HTER, then FAR and FRR,
and froze the selected threshold before test scoring. No DeepPrint weights
were trained or fine-tuned.

| Selected configuration | Result |
|---|---|
| Template | Arithmetic mean of four 512-value reference embeddings |
| Classifier | StandardScaler + RBF SVC, `C=10`, `gamma="scale"` |
| Validation threshold | `-0.26239420896066934` |
| Validation | 40 genuine / 200 impostor; accuracy 85.83%, balanced accuracy 84.50%, AUC 0.8868, FAR 13.50%, FRR 17.50%, HTER 15.50%, EER 17.25%; TN=173, FP=27, FN=7, TP=33 |
| Test | 80 genuine / 400 impostor; accuracy 82.92%, balanced accuracy 79.75%, AUC 0.8455, FAR 15.50%, FRR 25.00%, HTER 20.25%, EER 22.38%; TN=338, FP=62, FN=20, TP=60 |

These results do not establish a population error rate or a secure operating
point. The person counts are too small for production readiness. The test
cohort was held out from the person-based training/validation split, but the
overall dataset remains a tiny sample.

## API and storage behavior

- `GET /api/fingerprint/deepprint/status` reports encoder/SVM presence,
  integrity, dimensions, hashes, threshold, readiness, and Demo Mode status.
- `GET /api/fingerprint/deepprint/enrollment?user_id=...` reports the selected
  gallery's reference count and template readiness.
- `POST /api/fingerprint/deepprint/enrollment` accepts `user_id`, explicit
  `consent`, and exactly `reference_1` through `reference_4`. It rejects
  unreadable/low-quality and duplicate images, extracts the actual embeddings,
  and atomically updates the gallery pointer only after validation and file
  creation succeed. A failed replacement preserves the prior gallery.
- `POST /api/fingerprint/deepprint/verify` accepts `user_id` and `file`, loads
  only that selected participant's gallery, extracts the probe, builds the
  1,025-value pair vector, and returns the actual SVM score and threshold
  decision. It does not simulate results.
- On startup, SQLite migrates an older DeepPrint gallery table whose threshold
  column was constrained to `[0,1]`. SVC decision margins are not probabilities
  and the validated threshold is negative, so the migration transactionally
  rebuilds only that additive gallery table while copying all existing gallery
  rows. A regression test verifies row preservation and accepts the selected
  negative threshold.
- Galleries store processed embeddings/template and model metadata, not raw
  images. The local SVM artifact hash is
  `8507111bc2902b9bee46e7e3f3a34c5ec2e3e46ff83e9364f39b2583a5a01e0c`.
- Missing or invalid assets fail closed. The UI previews four references and a
  separate probe, displays backend decisions/errors, and warns that the
  selected participant workflow is Demo Mode.

The exact model metadata, splits, hashes, and experiment metrics are recorded
in `backend/ml_artifacts/VeriSense_Fingerprint/manifests/model_manifest.json`.
The raw archive, extracted images, embeddings, and experiment outputs are in
ignored `data/` paths and must not be committed.

## Reproducible scripts and Windows setup

From the repository root, use the optional CPU DeepPrint environment (not the
ECAPA environment):

```powershell
python -m venv .venv-deepprint
.\.venv-deepprint\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m pip install -r backend\requirements-fingerprint-deeprint.txt
$env:PYTHONPATH = "backend"
python -m uvicorn app.main:app --app-dir backend --reload
```

No CUDA is required. A setup without the local checkpoint/SVM remains
unavailable and fails closed. The upstream modules, license, and commit note
are retained under `backend/app/services/fingerprint/deepprint/vendor/`.
Reproducible inventory, extraction, training, and API smoke scripts are under
`backend/scripts/` (`prepare_uareu_manifest.py`,
`extract_fingerprint_embeddings.py`, `train_fingerprint_svm.py`, and
`smoke_deepprint_api.py`).

## Verification performed

- Official checkpoint strict-load and frozen-weights checks passed; actual
  sample inference returned finite 512-D embeddings.
- The app's default Python runtime has PyTorch but no torchvision. Runtime
  status now requires PyTorch only; the tensor preprocessing is reproduced
  without torchvision. Its 299×299 output matched the previous torchvision
  transform exactly on a real U.are.U image.
- Real-data extraction passed for all 520 U.are.U TIFFs.
- Real-data SVM training, validation selection, and held-out person test
  scoring completed with the metrics above.
- Real API smoke used actual dataset images, the real frozen encoder, and the
  trained SVM against temporary SQLite/gallery storage. A genuine claim was
  accepted at score `0.627337`; an impostor claim was rejected at score
  `-2.164331`; threshold `-0.262394`. Decisions matched the saved trial rows.
- A second isolated campaign exercised genuine, same-person/different-finger,
  different-person, invalid-image, and replacement cases through the API.
  Its selected genuine trial was rejected (score `-1.221584`, threshold
  `-0.262394`), a false rejection. Both selected impostor trials were rejected.
  See `docs/DEEPPRINT_INTEGRATION_SECURITY_TEST_REPORT.md` for scores, metrics,
  and security limitations. The earlier accepted genuine trial and this later
  false rejection are different samples; neither alone estimates reliability.
- At the unchanged threshold, the saved person-disjoint test partition has
  precision **49.18%** and recall **75.00%** (80 genuine and 400 impostor
  claims). Validation precision/recall were 55.00%/82.50%. These exploratory
  claims are correlated and are not population estimates. No threshold or
  model tuning was performed in the security test campaign.
- Focused DeepPrint backend tests: **16 passed**. Frontend TypeScript and
  production build passed (`npm run build`). A full backend suite was
  attempted, but did not complete: the verbose run stalled in the existing
  `test_voice_feature_dimension_and_finite` audio preprocessing test under
  Python 3.13. A second run excluding that test module also stopped making
  progress partway through, so no full-suite pass is claimed. These stalls are
  outside the DeepPrint files; focused DeepPrint tests and the real API smoke
  completed successfully.
- The API smoke and tests used isolated temporary database/gallery paths. No
  production SQLite database, active model pointer, Face/Voice model, or
  legacy fingerprint artifact was changed.

## Remaining limitations

1. Checkpoint-specific usage terms and U.are.U dataset terms remain unresolved.
2. Only seven people are represented; validation has one person and test has
   two. The metrics are exploratory and not sufficient for production
   activation.
3. Participant selection is not authentication. A production gallery needs
   trusted server-side identity binding and authorization.
4. No scanner live-capture end-to-end test was performed; this workflow uses
   uploaded dataset images. Do not describe it as secure or production-grade
   biometric verification.

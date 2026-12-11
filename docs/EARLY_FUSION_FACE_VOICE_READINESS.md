# VeriSense Face + Voice Early Fusion Readiness

**Assessment date:** 2026-11-16
**Status:** `BLOCKED_NO_REVIEWED_IDENTITY_CROSSWALK`
**Training performed:** No. No paired face/voice dataset is available in the repository.

## Findings and implementation plan

The repository has an existing generic fusion path, but it is not the requested
ECAPA pair-feature early-fusion experiment. The current helper in
`backend/app/features.py` independently L2-normalizes the application Face and
`improved_v2` Voice descriptors and concatenates them; the app training route
uses same-user/same-session rows from its SQLite sample store. Its Voice block
is the handcrafted 84-value MFCC/delta-MFCC/ZCR/RMS representation. It does
not use the packaged frozen ECAPA-TDNN 192-D embeddings, nor does it implement
the requested experimental comparison of Face-only, ECAPA Voice-only, and
fused pair-feature models on a research dataset. That existing route and its
API contract were left unchanged.

The safe next implementation plan is:

1. Obtain a research dataset with documented consent/usage terms, raw face and
   audio samples, and verifiable shared identity labels. Create a reviewed
   crosswalk; do not infer identity matches from names or filenames.
2. Run the existing Face `improved_v2` extractor and packaged frozen ECAPA
   extractor without changing their model or preprocessing contracts.
3. Require enough shared identities with at least four enrollment samples and
   one separate probe per modality. Split canonical identities—not captures—
   into disjoint train, validation, and test cohorts.
4. Build the existing pair representations, fit separate Face and Voice block
   scalers on training rows only, concatenate, and compare Face-only,
   ECAPA-only, and early-fusion RBF-SVM candidates using identical trials.
5. Select parameters and thresholds on validation only, freeze them, then
   evaluate once on the held-out test identities. Keep results research-only;
   do not connect this model to production authorization without a separate
   security and identity-ownership review.

Steps 1–3 cannot currently be completed with the local data, so model training,
threshold calibration, inference API and UI activation were correctly stopped.

## Existing modality contracts

| Modality | Existing feature representation | Pair representation | Preprocessing / model |
|---|---|---|---|
| Face | 8,110 values: HOG 8,100 + uniform LBP 10 | 16,221 values: absolute difference, element-wise product, cosine | Active artifact `lfw_face_combined_svm`; `improved_v2`: image decode/grayscale, Haar face localization, crop/quality checks, resize to 128×128, optional denoise/CLAHE and eye alignment, then HOG + LBP. Active pointer had threshold override `0.55` at inspection; the deployed artifact's stored validation threshold is `0.5091415136190468`. |
| Voice speaker verification | Frozen ECAPA-TDNN, 192-D normalized speaker embedding | 385 values: absolute difference 192 + product 192 + cosine 1 | Packaged ECAPA preprocessing and encoder; four normalized reference embeddings are averaged and the mean normalized. Packaged SVM threshold is `0.6839905422523274`. Whisper command recognition is separate and is not used. |

Read-only artifact hashes at inspection: active LFW Face artifact
`15ff214e1af03ee01558e08209ad74c3589e4df0c4ec3ddaa69fc1740e643863`;
ECAPA encoder `d9cff3906640e54efba8853c69f257cd29d53a8588b88f37a699c4cb9f941bc3`;
ECAPA SVM `ffc7011591e9735528fb9104779e7360be443153a7d8c404bde45c6746a8f87a`.

The requested experimental fused pair row would have 16,606 values before
normalization (`16,221 Face + 385 ECAPA Voice`). Each block must be scaled
independently using training-only statistics. No such scaler or fusion
classifier was fitted because there are no legitimate paired training rows.

## Dataset inventory

The face counts below were checked from local files and the saved LFW
extraction manifest. The ECAPA package contains trained artifacts and notebook
outputs, not its original raw audio dataset or a reusable audio manifest.

| Source | Identities | Samples | Usable feature samples | Split/notes |
|---|---:|---:|---:|---|
| LFW face source | 5,749 | 13,233 | 12,155 finite successful `improved_v2` descriptors | 5,433 identities have ≥1 usable descriptor; 389 have ≥5. Existing LFW split is face-only and cannot be reused as a multimodal split. |
| ORL face source | 40 anonymous subject folders | 400 PGM images | Not extracted for this fusion audit | Ten images per subject; no subject-name crosswalk to voice IDs. |
| Local voice research samples/manifests | 0 available | 0 audio files under `datasets/`; no local voice sample manifest | 0 | The ECAPA package says raw dataset files are not included. Production/private user galleries were not inspected or used. |
| ECAPA notebook's embedded LibriSpeech run summary | 80 speaker IDs reported | 5,323 utterance records reported (2,184 train / 519 validation / 2,620 test) | Not available locally | Embedded run output only; raw files and speaker metadata are absent. These numeric speaker IDs have no reviewed crosswalk to LFW names or anonymous ORL subjects. |

**Verified shared Face–Voice identities: 0. Usable paired research samples:
0.** This means no shared identity is established in the available local
research files; it is not a claim that the real people represented by the two
unrelated datasets can never overlap. No database samples were used to fill
the gap.

The inventory run is
`data/experiments/early_fusion_preparation/early_fusion_prep_20261116T072155/`.
Its manifest hash, per-identity LFW counts, status, and explicit zero voice
manifest counts are in `inventory.json` and the CSV files. The LFW manifest
SHA-256 is `587cfc609cd0dd83211d525f266a4c2eb51d3e654561695e79123d3b111c30a2`.

## Preparation utility

Added `backend/app/services/fusion/dataset_inventory.py` and
`backend/scripts/audit_early_fusion_pairing.py`. The utility:

- Counts total/usable samples per identity from explicit manifests.
- Requires a crosswalk containing `face_identity`, `voice_identity`,
  `canonical_identity`, and non-empty `evidence` before it reports shared
  identities.
- Rejects ambiguous many-to-one mappings and duplicate sample IDs.
- Reports identities with at least five usable samples in each modality,
  enough in principle for four references and a separate probe.
- Never matches identical labels or filenames automatically. It distinguishes
  possible same-identity sample combinations from explicit shared `pair_id`
  capture/session matches.
- Writes only to a new output directory and does not read the production
  SQLite database or private galleries.

Example after a voice manifest and reviewed crosswalk have been collected:

```powershell
python backend/scripts/audit_early_fusion_pairing.py `
  --face-manifest path\to\face_manifest.csv `
  --voice-manifest path\to\voice_manifest.csv `
  --identity-crosswalk path\to\reviewed_identity_crosswalk.csv `
  --out data\experiments\early_fusion_preparation\inventory_run_001
```

The utility's current local audit used the LFW manifest and omitted the voice
manifest and identity crosswalk because neither exists locally. It therefore
returned `BLOCKED_NO_REVIEWED_IDENTITY_CROSSWALK`, with zero eligible identities
and zero paired sample capacity.

## Model/API and security boundary

No early-fusion model artifact, scaler, split, trial set, threshold, API route,
or UI was added. No existing Face, ECAPA Voice, Whisper, DeepPrint, legacy
fingerprint, enrollment, or authorization code was changed. The existing
generic app fusion route still uses its existing app database pipeline and
84-D handcrafted Voice features; it must not be reported as this ECAPA-based
research experiment.

There is no newly introduced authenticated identity flow. Participant IDs and
same-user/session database joins do not create a research ground-truth
crosswalk. Existing production records and private galleries were not accessed
for this task. Any future study needs explicit consent, a reviewed identity
mapping, and a participant-disjoint design before training.

## Verification

- Inventory CLI executed against the saved 13,233-row LFW manifest; found
  5,749 identities, 12,155 usable descriptors, no voice manifest, and no
  reviewed crosswalk.
- New inventory and existing generic fusion unit tests:
  `python -m pytest -q --tb=short --basetemp=..\.pytest-early-fusion-prep tests\test_fusion_dataset_inventory.py tests\test_fusion.py`
  from `backend`: **8 passed**.
- Face regression selection: **37 passed**. Fingerprint regression selection
  (DeepPrint + legacy minutiae): **19 passed**.
- Voice regression selection (`test_voice_command_audio_policy.py` and
  `test_voice_package_integration.py`) produced no progress/output for about
  105 seconds and was interrupted. It is **incomplete**, not a pass. No voice
  source or model files were changed.
- Frontend `npm run build`: passed (TypeScript and Vite; 2,495 modules).
- The full backend suite was not run after the focused Voice selection stalled;
  there is no full-suite pass claim.
- No model training, threshold selection, API integration, or frontend changes
  were performed because there are zero validated paired identities. No
  fusion API integration was attempted.

## Readiness

- **Research model readiness:** blocked; no eligible paired face/ECAPA voice
  data, no trained fusion classifier, and no validation threshold.
- **Demo readiness:** the existing generic fusion functionality is unchanged;
  it is not the new ECAPA early-fusion candidate described in this report.
- **Production authentication readiness:** not assessed or claimed. No new
  model is production-ready, and no participant selection or dataset label is
  treated as authentication.

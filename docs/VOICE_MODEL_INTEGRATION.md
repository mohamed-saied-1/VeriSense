# VeriSense voice model integration

## Speaker model

The speaker-verification runtime uses the supplied package at
`backend/ml_artifacts/VeriSense_ECAPA_Speaker_Verification/VeriSense_ECAPA_Speaker_Verification/`.
The package checksum manifest verified all 12 listed files. The package manifest
identifies ECAPA-TDNN embeddings (192 values), a linear SVM pair classifier
(385 values), four enrollment references, and a frozen validation threshold of
`0.6839905422523274`. Model version:
`verisense-ecapa-20261112-encd9cff390-svmffc70115`. The classifier is loaded
from the package; application enrollment never fits or updates it.

For enrollment, the packaged preprocessing and encoder create four finite,
normalized 192-D reference vectors. The packaged `_template` rule L2-normalizes
each reference, takes their element-wise mean, then L2-normalizes that mean.
The private gallery stores the four vectors and resulting template. Verification
compares a query to that template using the package's pair feature constructor
(absolute difference, element-wise product, cosine similarity) and the supplied
SVM, then applies the package's validation threshold. The application also
returns the four reference/query cosine similarities as diagnostics; those are
not individual SVM margins or probabilities.

## Notebook cross-check

The supplied notebook is
`backend/ml_artifacts/VeriSense_ECAPA_Speaker_Verification/VeriSense_Voice_Verification_and_Speech_Recognition_ECAPA_Whisper (2).ipynb`.
Its SHA-256 is
`fce3ed6e2d40b4848c8679fedc0b0e20ea45cc29c6d150c668e66ca4a71b201c`.
The feature-extractor source from its `%%writefile` cell and the runtime source
string from the notebook match the corresponding packaged `.py` files exactly.
The notebook's normalized four-reference mean template, 385-value pair
features, validation-only minimum-HTER threshold, and poor-quality recapture
rule agree with the exported package used by the app. The notebook itself is
outside the 12-file package checksum manifest. It was inspected as text but its
cells were not executed; in particular, training and package-export cells were
not run.

The encoder checkpoint is loaded only from verified local package files. The
package's YAML references a remote Hugging Face identifier and a missing `.txt`
label file even though the archive includes local weights and
`label_encoder.ckpt`. The adapter creates a checksum-keyed YAML copy in private
runtime cache, redirects it to the local checkpoint, and disables network
fetching. It does not edit the package or model weights. The supplied SVM was
serialized with scikit-learn 1.6.1, so the ECAPA speaker runtime fails closed
unless that exact sklearn version is installed.

Install the base backend dependencies, then install the tested ECAPA pins in a
dedicated virtual environment:

```powershell
# Run these commands from the VeriSense project root.
python -m venv .venv-ecapa
.\.venv-ecapa\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m pip install -r backend\requirements-ecapa.txt
# From the project root, point Uvicorn at the backend package directory.
python -m uvicorn app.main:app --app-dir backend --reload
```

`app` is the Python package inside `backend/`. If the terminal is already in
`backend/`, launch without the extra `backend` app-dir:

```powershell
python -m uvicorn app.main:app --reload
```

Using `--app-dir backend` while already inside `backend/` makes Uvicorn search
in `backend/backend/`, causing Python to fail to find the `app` package.
Likewise, launching from the project root without `--app-dir backend` does not
put the package on Python's import path.

The exercised isolated environment used Python 3.13.3, PyTorch/TorchAudio
2.10.0 CPU, SpeechBrain 1.1.2, and scikit-learn 1.6.1. The installed machine
had no Python 3.12 runtime available; Python 3.13 was successfully used for
checkpoint load and SVM inference. On a machine with Python 3.12, that version
can be used to create `.venv-ecapa` instead.

The old MFCC speaker extractor, SVM and threshold are no longer used for
speaker verification. Existing three-reference 124-D galleries are preserved
and reported as `LEGACY 3/4`; they cannot be scored by ECAPA. The account owner
must explicitly consent to replacement and complete four-reference enrollment.
A failed or incomplete replacement leaves the old file and database pointer
untouched. A successful replacement atomically writes a new private gallery
and updates the database pointer before removing the old file.

## Enrollment, storage and session ownership

The app has no independent password-login service. An accepted face result
issues a short-lived voice session bound server-side to the participant. Only
the opaque token hash is stored in SQLite; the browser sends the token in
`X-Voice-Session`. The API derives gallery ownership from that session and does
not accept a browser participant ID to select another gallery.

Enrollment requires explicit consent and exactly four distinct WAV recordings,
each 3-8 seconds. The API validates decoding, packaged audio quality, duration,
finite 192-value embeddings, source hashes and near-duplicate embeddings. It
stores no raw recordings. Temporary extraction files are deleted immediately;
the frontend releases its recording blobs after successful enrollment and keeps
them only after a failure so the user can retry. The per-account private NPZ
contains four embeddings, the normalized mean template, hashes, quality
categories, model/config IDs, timestamp and reference count. It is not a
training dataset.

The enrollment page shows saved reference count and template readiness from the
backend gallery metadata. Four valid references show `VOICE: 4 stored` and
`MEAN TEMPLATE: READY`; an old gallery shows `LEGACY 3/4` and `NOT READY`.
The session expires after five minutes idle, ten minutes absolute, or 20
confirmed actions. Successful authenticated voice requests refresh idle activity
at completion; browser recording does not. Expiry returns HTTP 401 with a
Face Verification restart instruction and does not delete the gallery.

## Voice command Demo Mode

The existing frozen Whisper-Tiny EN command recognizer remains separate from
speaker verification. The user first submits a distinct 3–8 second sample to
`POST /api/voice/verify`. Only an `ACCEPTED` ECAPA decision creates a
server-side authorization bound to that session token hash and participant;
it expires after five minutes and is cleared after a rejected speaker check or
session revocation. A face-issued session alone cannot authorize command
recognition. The short command is sent separately to Whisper without running
ECAPA on it. Whisper's packaged limits are 0.25–6 seconds total and at least
0.16 seconds of active speech. This is separate from ECAPA's unchanged
requirement for at least 2.0 seconds after silence trimming. The five command IDs are `OPEN_DASHBOARD`, `OPEN_ANALYTICS`,
`SHOW_PROFILE`, `OPEN_REPORTS`, and `OPEN_HISTORY`; `UNKNOWN_PHRASE` is always
rejected. Command open-set calibration is not ready, so results remain
untrusted Demo Mode suggestions and never authenticate a user.

A permitted command requires a valid server session, successful speaker check,
a database permission row, an allowlisted command, and explicit confirmation.
Only fixed, read-only in-app navigation is supported. Cancel consumes the
pending ticket. No arbitrary URL, operating-system command, account change, or
sensitive state-changing operation is available. Permissions default to denied
and are administered with `VERISENSE_ADMIN_TOKEN`; no admin token is embedded
in the frontend.

## API behavior

| Method and path | Purpose |
|---|---|
| `GET /api/voice/enrollment` | Return authenticated owner's actual private gallery status and count. |
| `POST /api/voice/enrollment` | Submit `consent`, `sample_1` through `sample_4`; optional confirmed `replace_existing`. |
| `POST /api/voice/verify` | Verify against the session owner's four-reference normalized mean template. |
| `DELETE /api/voice/session` | Revoke the current voice session. |
| `POST /api/voice/commands/preview` | Speaker-gated command suggestion, subject to permission. |
| `POST /api/voice/commands/confirm` | Recheck permission and consume explicit read-only navigation confirmation. |
| `POST /api/voice/commands/cancel` | Consume a pending ticket without navigation. |

Voice score values are raw SVM margins, not probabilities or confidence
percentages. The prototype provides no liveness, replay detection, or spoof
resistance. Open-set calibration is not ready; do not describe voice matching as
production-grade security or use Demo Mode for consequential authorization.

## Validation performed

- All 12 package SHA-256 entries matched the supplied manifest.
- The supplied SVM loaded under the isolated scikit-learn 1.6.1 environment;
  its input dimension is 385 and the real adapter produced a finite SVM score
  from a 385-value pair. The threshold came from package metadata.
- The SpeechBrain 1.1.2 adapter loaded the actual local ECAPA checkpoint with
  network fetching disabled. Synthetic waveform checks produced finite,
  normalized 192-value features with the packaged preprocessing and confirmed
  that its temporary upload file is removed. This measures runtime wiring,
  not speaker identity performance.
- Backend suite: **148 passed, 1 skipped** with
  `python -m pytest -q --tb=short --basetemp=.pytest-ecapa-full-final tests`
  from `backend` and `NUMBA_CACHE_DIR` set to a workspace-local cache. The
  skipped test is version-gated under the default scikit-learn 1.8.0 runtime;
  actual checkpoint loading and inference were separately executed with the
  pinned 1.6.1 environment.
- Frontend production build: `npm run build` passed from `frontend` (TypeScript
  project build and Vite bundle).
- API tests use isolated temporary SQLite and gallery directories. Their audio
  fixtures and ACCEPTED/REJECTED outcomes are controlled test fixtures, not
  genuine biometric trials.
- No real microphone end-to-end enrollment or speaker trial was performed.
- No model was retrained. Face models, active face pointer/threshold, and
  production participant records are outside this integration.

### Short-command regression (2026-11-12)

- The live `/api/voice/commands/preview` contract is multipart `file` plus
  `X-Voice-Session`; the React client already used these correctly and did not
  override the multipart content type. The prior 422 came from the route
  passing this naturally short command recording through ECAPA preprocessing,
  which requires at least 2.0 seconds of speech after trimming. It was not a
  FastAPI multipart mismatch for the reported request.
- Voice Commands now has a distinct 3–8 second speaker-verification stage.
  An accepted `/api/voice/verify` result creates a five-minute, server-side
  authorization bound to that exact session token hash and participant.
  Command preview and confirmation require this record. Rejected speaker
  verification clears it. Short commands go only through the existing Whisper
  path; ECAPA preprocessing, model, and threshold were not changed.
- Whisper's actual runtime requires at least 4,000 samples at 16 kHz (0.25 s),
  uses a packaged six-second maximum, resamples non-16-kHz browser WAVs, and
  checks the packaged minimum 0.16 seconds of active speech. It does not pad
  short audio. Empty, corrupt, too-short, speech-free, and overlong inputs
  remain rejected with specific 422 messages. FastAPI missing-field errors
  remain 422 and now name the missing field without echoing upload contents.
- Verification: focused route/audio-policy tests **24 passed, 1 skipped**;
  full backend suite **169 passed, 1 skipped**; `npm run build` passed.
  API tests use the existing fake runtime and temporary DB/gallery fixtures.
  The actual frozen Whisper encoder and SVM processed one synthetic 0.5-second
  waveform through the short-command path. Short waveform policy tests also use
  synthetic voiced/silence fixtures; these do not measure recognition accuracy.
  No real speaker-to-short-command
  or browser microphone end-to-end test was performed.

## Limitations

This prototype issues voice sessions after a face acceptance but has no
independent account login service. ECAPA/SVM open-set performance is not
independently calibrated for this deployment domain, the package's estimator is
version-sensitive, and no real microphone validation or spoof testing was
performed. Retain Demo Mode and require separate security and consented
real-device validation before any consequential use.

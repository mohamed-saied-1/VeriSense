# VeriSense — Codex Handoff (Updated)

## Goal
Integrate the exported voice ML systems into the user's **existing** VeriSense React + FastAPI application. Preserve the current UI, especially the existing Face Enrollment page's visual patterns. Do not rebuild the application, retrain the models, or invent endpoint/database structures before inspecting the repository.

## Current ML architecture

### 1. Speaker Verification — Traditional ML
- Answers: **Who is speaking?**
- Uses the exported traditional-ML speaker-verification model, feature extractor, preprocessing config, normalization metadata, and threshold policy.
- The speaker gallery is per application user and must be created by the app's Voice Enrollment page (see Voice Enrollment below).
- Speaker verification and command recognition are separate tasks. Do not let the command recognizer authenticate a user.

### 2. Voice Command Recognition — frozen Deep Learning encoder + Traditional ML classifier
- Answers: **What command was spoken?**
- Frozen `openai/whisper-tiny.en` encoder, pinned in the experiment to repository revision `87c7102498dcde7456f24cfd30239ca606ed9063`.
- Encoder output is pooled into 768-dimensional audio embeddings.
- `StandardScaler` + linear SVM, selected on validation with `C=0.1`, `gamma=scale`.
- Whisper is not fine-tuned. Do not replace this classifier with MFCC command recognition, an ASR transcript parser, or an LLM.

### Five supported command phrases

| Command ID | Exact phrase |
|---|---|
| `OPEN_DASHBOARD` | `Open dashboard` |
| `OPEN_ANALYTICS` | `Show analytics` |
| `SHOW_PROFILE` | `Show my profile` |
| `OPEN_REPORTS` | `Show reports` |
| `OPEN_HISTORY` | `Show history` |

`UNKNOWN_PHRASE` is the reject class. `QUALITY_NEGATIVE` is an audio-quality audit set, not a command class. Isolated-word application command recognition is disabled.

## Latest experiment results supplied by the user
- Collection audit: READY; 157 eligible recordings; Training 11 participants, Validation 2, Testing 2; 0 class/split gaps; 0 invalid audio; no split overlap; 0 unassigned.
- Command model: Whisper-Tiny EN embeddings + SVM; validation macro-F1 `1.0`; test accuracy `0.939394` (93.94%); balanced accuracy `0.933333` (93.33%); test macro-F1 `0.944444` (94.44%).
- These results are from a small held-out speaker-independent test partition and should be described as experimental, not a production guarantee.

## Calibration and Demo Mode — critical
The last shown validation evidence:
- Known command samples: 10 / 20 minimum.
- `UNKNOWN_PHRASE`: 6 / 20 minimum.
- `QUALITY_NEGATIVE`: 4 / 10 minimum.
- Validation quality gate rejected 0/4 quality-negative probes (all four were accepted).
- The held-out test quality-negative report showed 2/2 rejected, but test data must never be used to tune thresholds or decide readiness.
- `open_set_ready` is **false** and no calibrated rejection threshold was produced.

A controlled Demo Mode was enabled:
- Five known-command candidates can be previewed.
- `UNKNOWN_PHRASE` is rejected when predicted by the classifier.
- Every one of the five actions requires explicit confirmation.
- Speaker verification, valid server-side session, and server-side database permissions remain mandatory.
- Do not mark `open_set_ready=True`, invent a threshold, or claim production readiness.
- Explicit confirmation is an extra safeguard. It does not replace speaker verification, authentication, or authorization.

## Voice Enrollment — IMPORTANT UPDATED DECISION
Do **not** transfer or use the Colab `participant_101.npz` gallery as an application user's enrollment. That file belongs to the experiment/demo workflow only.

Implement Voice Enrollment directly in the existing React app, matching the existing Face Enrollment page's design, components, interaction patterns, status display, and API conventions.

Required behavior:
1. The currently authenticated application user opens Voice Enrollment.
2. The page records exactly three **distinct** microphone clips, each 3–8 seconds long. Each clip has Start, Stop, Replay, Retake, and Save/Continue controls consistent with the Face Enrollment UX.
3. React sends the three audio clips to FastAPI over an authenticated, size-limited endpoint.
4. FastAPI validates consent, type/format, duration, sample rate conversion, audio quality, and that all three clips are distinct and usable.
5. FastAPI derives the account identity from the trusted authenticated session. Never accept a browser-supplied `user_id`, `participant_id`, role, or gallery path as the identity authority.
6. Extract enrollment features using the **exact exported Speaker Verification** feature extractor, preprocessing configuration, normalization rules, and artifact version. Do not use Whisper command embeddings for speaker enrollment.
7. Build a feature-only speaker gallery and store it in a private backend data directory or the existing secure storage design, keyed to the authenticated application user through a server-side mapping.
8. Persist enrollment status and timestamp using the existing database schema/conventions. Prevent one user from replacing another user's gallery. Define an explicit re-enrollment flow rather than silently overwriting.
9. Do not expose gallery files or feature vectors through static frontend assets, public API responses, logs, or Git.
10. Verification requests must resolve the expected gallery from the authenticated server-side user mapping. The browser must not choose whose gallery is checked.

Voice Enrollment must be a normal frontend feature for every application account. `participant_101` is not a production user identity and is not a required local test gallery.

## Required command/authorization flow
1. Authenticate the application user; derive account identity from trusted server session.
2. Resolve that user's enrollment/gallery server-side.
3. Run speaker verification using the exported Traditional ML pipeline.
4. If audio is poor or speaker verification rejects, stop before command execution.
5. Run Whisper embeddings + SVM to classify the phrase.
6. Reject `UNKNOWN_PHRASE`, invalid model states, malformed/poor-quality audio, or missing artifacts.
7. Map only the five known command IDs through a server-owned allowlist and semantic action catalog.
8. Query the user's actual DB permissions on the server for the current action.
9. In Demo Mode, require explicit action-specific confirmation before all five actions. Confirmation is additional protection, not authority.
10. Execute only a server-owned semantic action. The frontend must not supply an arbitrary route, role, permission, target user, or `allowed=true` flag.

Notebook/session policy values previously specified include idle TTL 60s, absolute TTL 300s, and maximum 20 actions per verification session. Inspect the exported `action_contract.json` and authorization policy; use package values as authoritative if they differ, and enforce them server-side.

## Export package
The Colab export is expected at:

`MyDrive/VeriSenseVoice/exports/VeriSense_Voice_Model_Package.zip`

The latest ZIP must be rebuilt after Section 14 and `verisense_finalize_demo_export()`, then pass Section 15 integrity checks. Inspect the actual ZIP and its `SHA256SUMS.txt`; the package contents are authoritative.

Expected logical components include:
- Speaker Verification: model files, feature extractor, preprocessing/feature config, normalization metadata, threshold policy, metadata.
- Phrase Commands: Whisper encoder checkpoint/config, Whisper embedding + SVM bundle, embedding config, command metadata/catalog, runtime module.
- Integration/action contract, authorization policy, evaluation reports, dependency information, hashes.

Do not assume exact filenames or directory layout until you inspect the ZIP. Do not include raw LibriSpeech, raw command recordings, or Colab Drive paths in the deployed application. App inference must load local backend artifacts once at startup; do not download model weights on every request or app start if package checkpoint files exist.

## What Codex should be given
1. The existing VeriSense repository (open the actual project folder in VS Code/Codex).
2. The latest `VeriSense_Voice_Model_Package.zip` extracted into a backend-only artifacts folder.
3. This handoff documentation.

Do NOT provide raw recordings, Colab `participant_101.npz`, Google Drive credentials, Hugging Face tokens, API keys, `.env` secrets, or passwords.

## Validation status
The notebook reported 13 simulated authorization tests passed. They were not live React, FastAPI, browser microphone, or real database end-to-end tests. Codex must run and report actual tests, distinguishing unit/mocked tests from live integration tests.

# Codex Task — Integrate VeriSense Voice ML and Frontend Enrollment

Read `CODEX_HANDOFF.md` and `TRANSFER_CHECKLIST.md` completely before editing.

## Phase 1 — Inspect the real project and artifacts
1. Map the repository tree. Identify the actual React app, FastAPI entry point, routers, auth/session implementation, database models/migrations, permissions/roles system, existing Face Enrollment page, and any voice-related UI/API code.
2. Inspect the extracted `VeriSense_Voice_Model_Package` ZIP contents and verify `SHA256SUMS.txt`.
3. Read the package metadata, speaker feature extractor/config, normalization and threshold policy, Whisper embedding config, command SVM bundle, command catalog, exported runtime code, action contract, authorization policy, requirements.
4. Report exact paths, current architecture, missing pieces, dependency conflicts, and a concise implementation plan before modifying files.
5. Do not assume endpoint names, DB schema, model signatures, or package paths. Derive them from the code and package.

## Phase 2 — Implement backend model services
1. Implement/load the exported Traditional ML Speaker Verification runtime.
2. Implement/load the frozen Whisper-Tiny EN encoder + 768-D embeddings + StandardScaler/linear SVM phrase runtime.
3. Load large models once at FastAPI startup/lifespan, not per request.
4. Use exported preprocessing, thresholds, labels, and configs exactly. Do not retrain or substitute models.
5. Add safe audio input validation, file-size/duration limits, mono 16 kHz conversion as required, temporary-file cleanup, and non-sensitive error reporting.

## Phase 3 — Implement Voice Enrollment in React and FastAPI
1. Inspect and reuse the existing Face Enrollment page's layout, styles, components, UX, loading/error states, and API patterns.
2. Build a dedicated Voice Enrollment page/section for the logged-in user.
3. Capture exactly three distinct clips, each 3–8 seconds; support Start, Stop, Replay, Retake, and submit. Show per-clip duration and quality/validation feedback.
4. Submit all three clips to an authenticated FastAPI endpoint.
5. On the server, derive the account ID exclusively from the trusted auth session. Never trust user_id/participant_id sent by React.
6. Validate consent, audio format, duration, quality, and distinctness; process each clip through the exact exported Speaker Verification feature extractor/config.
7. Create and persist a private feature gallery mapped to that authenticated account. Store enrollment status/time in the existing DB architecture. Protect other users' galleries; support a deliberate re-enrollment procedure.
8. Do not use `participant_101.npz` as an application gallery. Do not expose galleries/features in frontend static files, API responses, logs, or Git.

## Phase 4 — Implement verified voice command flow
Use the server-side order in `CODEX_HANDOFF.md`:
- authenticated user/session -> their server-mapped enrollment -> speaker verification -> command classification -> known-command allowlist -> server-side DB permission lookup -> action-specific confirmation in Demo Mode -> server-owned semantic action.

Commands:
- `OPEN_DASHBOARD` — `Open dashboard`
- `OPEN_ANALYTICS` — `Show analytics`
- `SHOW_PROFILE` — `Show my profile`
- `OPEN_REPORTS` — `Show reports`
- `OPEN_HISTORY` — `Show history`
- `UNKNOWN_PHRASE` — reject / no action

Do not let a command prediction authenticate or authorize. Do not permit unknown commands, arbitrary paths, arbitrary actions, browser-supplied roles, or user-selected galleries.

Keep Demo Mode because open-set calibration is NOT READY. Known predictions may be previewed, `UNKNOWN_PHRASE` is rejected when predicted, and every one of the five actions requires explicit confirmation. Still require speaker verification, valid server session, and DB permissions. Do not set open_set_ready=True or invent a calibrated threshold.

## Phase 5 — Test and document
Add/run tests for:
- all five command IDs;
- UNKNOWN_PHRASE rejection;
- malformed, too short/long, poor-quality, or oversized audio;
- duplicate enrollment clips;
- no enrollment / another user's gallery access attempt;
- rejected speaker;
- expired/invalid session;
- unauthorized DB permission;
- missing confirmation;
- allowed confirmed action;
- enrollment/re-enrollment access control.

Label mocked/unit tests separately from real API + DB + browser microphone integration. Run formatter, type checks, existing tests, and new tests. Report exact commands and actual results.

## Working rules
- Work inside the existing project. Do not create a replacement app.
- Preserve the current frontend design; use Face Enrollment as the reference for Voice Enrollment.
- Do not retrain, change model weights, or switch the ML methods.
- Do not add Colab/Google Drive dependencies to the deployed app.
- Keep artifacts and private gallery storage backend-only.
- Never commit secrets, raw voice recordings, personal galleries, model tokens, or `.env` credentials.
- Make small, reviewable changes; do not delete existing code/routes/components unless there is a demonstrated conflict.
- If an artifact is missing, report the precise missing path rather than fabricating or silently downloading a different model.

Start with Phase 1. After reporting findings and plan, continue implementing the integration in testable steps. Do not stop after producing only a plan.

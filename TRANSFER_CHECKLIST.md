# Transfer Checklist — Google Colab to Codex

## 1. Finish the Colab export
- [ ] Section 14 completed.
- [ ] `verisense_finalize_demo_export()` completed AFTER Section 14; it rebuilds/updates the package with Demo Mode behavior.
- [ ] Section 15 integrity checks reviewed; no ignored failures.
- [ ] Section 16 final report generated.
- [ ] Confirm the package ZIP timestamp/size reflects the latest export.

Expected Drive file:
`MyDrive/VeriSenseVoice/exports/VeriSense_Voice_Model_Package.zip`

Download from Colab:

```python
from pathlib import Path
from google.colab import files

package_path = Path(ZIP_PATH)
assert package_path.is_file(), f"Export package not found: {package_path}"
print("Package:", package_path)
print("Size MB:", round(package_path.stat().st_size / (1024 * 1024), 1))
files.download(str(package_path))
```

Do not use an older ZIP from before the Demo Mode finalizer. Do not download the training datasets or raw command recordings for app integration.

## 2. Prepare the local VeriSense project
1. Open the existing repository, previously located at `C:\Users\moham\Downloads\VeriSense` (use the actual current path if it moved).
2. Extract the downloaded model ZIP to a backend-only artifacts folder, suggested: `backend/ml_artifacts/VeriSense_Voice_Model_Package/`. Codex must inspect the repo and adjust this path to its conventions.
3. Copy `CODEX_HANDOFF.md`, `CODEX_PROMPT.md`, and `TRANSFER_CHECKLIST.md` to the repository root.
4. Ensure `.gitignore` excludes secrets, `.env`, raw audio, private galleries, local databases with personal data, and temporary uploads.

## 3. Do NOT transfer these
- Do not download or provide `participant_101.npz`. The app must create a new gallery for each authenticated application user through its own Voice Enrollment page.
- Do not provide raw training voice clips, raw LibriSpeech, or the 157 command recordings.
- Do not provide Google passwords, Drive auth tokens, Hugging Face tokens, API keys, or `.env` files.

## 4. Start Codex
Open Codex in the existing repository root and paste:

> Read `CODEX_HANDOFF.md`, `CODEX_PROMPT.md`, and `TRANSFER_CHECKLIST.md`. Inspect the existing app and the model package first. Reuse the existing Face Enrollment page as the design/UX reference for the new Voice Enrollment page. Do not use or request the Colab `participant_101.npz`; each app user must enroll three new 3–8 second clips through the frontend, and FastAPI must build/store that user's private gallery from the authenticated session. Then implement both model services and the permission-gated command flow without retraining models or rebuilding the app. Report exact changes and test results, clearly separating mocked tests from live integration tests.

## 5. Review Codex's result
- [ ] Existing Face Enrollment is reused as the Voice Enrollment UI reference.
- [ ] Voice gallery is created from 3 clips per authenticated account on the backend.
- [ ] Browser cannot choose another user's gallery or role.
- [ ] Speaker Verification and Whisper+SVM command recognition stay separate.
- [ ] Five command IDs only; UNKNOWN_PHRASE never executes an action.
- [ ] Demo Mode and explicit confirmation remain; server-side session and DB permissions are mandatory.
- [ ] No private gallery/audio/secrets committed or exposed.
- [ ] Real tests are reported separately from mocked/simulated tests.

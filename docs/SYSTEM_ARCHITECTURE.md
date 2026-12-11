# System architecture

The Vite/React client calls a localhost FastAPI service. The service validates consent, identity IDs, upload size, modality, file readability, and basic quality before writing any sample. SQLite stores participant metadata and private file paths; raw samples remain in the project `data/samples` directory and are never mounted as public static files. Model artifacts are kept in `data/models`.

```text
Browser (React) -> FastAPI validation -> extractor -> local sample store / SQLite
                                         -> pair classifier -> decision + audit attempt
```

Feature extraction lives in `app/features.py`; pair models and preliminary metrics in `app/verification.py`; routes in `app/main.py`; configuration and persistence are isolated. CORS defaults to the two localhost development origins. No cloud inference, external model download, or arbitrary OS command execution is present.

The default hierarchical flow evaluates face, then voice, and applies strict AND semantics. A request may explicitly require fingerprint as a third factor; if required, missing samples, missing models, and failed matches reject the request. Feature-level face+voice early fusion is implemented separately: only samples with the same participant and capture session are paired, each modality vector is L2-normalized, concatenated, and passed to its own pair classifier. Speech command recognition is not yet implemented.

Biometric data is sensitive. This prototype stores source samples locally under project `data/` to support repeat experiments; delete a participant from Enrollment to remove their sample files. It does not yet encrypt files or implement authenticated roles and short-lived sessions, so run it only on a trusted local machine with consensual research participants.

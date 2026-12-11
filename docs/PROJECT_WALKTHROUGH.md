# VeriSense: complete project walkthrough and implementation audit

**Audit date:** 7 November 2026 (workspace date)
**Repository state inspected:** source files, existing docs, automated tests, SQLite metadata, local sample/model inventory, and the current Python/Node environments.
**Important:** this describes what is in the repository now. Requested or pictured features are called out as **NOT IMPLEMENTED** or **NOT VERIFIED** where appropriate.

> **Gallery protocol update (2026-11-07):** Sections below that describe pair-level validation thresholds or maximum-reference inference are historical snapshots and are superseded by [GALLERY_VERIFICATION_PROTOCOL.md](GALLERY_VERIFICATION_PROTOCOL.md). Current live verification requires a `gallery_mean_v1` artifact, uses mean gallery aggregation, excludes a genuine evaluation probe by sample ID, and returns HTTP 409 for legacy artifacts. The old saved face models remain unchanged and incompatible; no real-data retraining/evaluation occurred during this protocol implementation.

## Table of contents

1. [Project overview](#1-project-overview)
2. [Development history](#2-development-history)
3. [Project structure](#3-project-structure)
4. [Frontend](#4-frontend)
5. [Backend and API](#5-backend-and-api)
6. [Database and data management](#6-database-and-data-management)
7. [Machine learning implementation](#7-machine-learning-implementation)
8. [Training, split, and current dataset](#8-training-split-and-current-dataset)
9. [Evaluation results and diagnostics](#9-evaluation-results-and-diagnostics)
10. [Four bonus features](#10-four-bonus-features)
11. [How to use VeriSense](#11-how-to-use-verisense)
12. [Installation and execution](#12-installation-and-execution)
13. [Testing and quality assurance](#13-testing-and-quality-assurance)
14. [Implementation gap analysis](#14-implementation-gap-analysis)
15. [One verification request, end to end](#15-one-verification-request-end-to-end)
16. [Short explanation for a presentation](#16-short-explanation-for-a-presentation)

## Status vocabulary

- **IMPLEMENTED AND VERIFIED** means there is code evidence and a relevant automated check or reproducible stored result.
- **IMPLEMENTED BUT NOT VERIFIED** means the code exists, but the real-device, real-data, or full workflow was not successfully tested here.
- **PARTIALLY IMPLEMENTED** means some of the described feature exists while meaningful parts are absent.
- **NOT IMPLEMENTED** means no corresponding functional code or API was found.
- **NOT VERIFIED** means this audit could not confirm successful operation. This is not the same as saying the code does not exist.

## 1. Project overview

### In simple terms

VeriSense is a local research application for trying out biometric **verification**. A person first claims an identity, such as participant ID `111`. The application then compares a new face image, voice recording, or fingerprint image with samples enrolled under that claimed ID. It returns a match score and an accept/reject result from a locally trained classifier.

The app does not search a population to discover who someone is. It asks a narrower question: **“Does this new sample look like the claimed participant’s enrolled samples?”** That is verification. **Identification** would ask “Which person in this database is this?”; that is not implemented.

The project is intended as an academic prototype for collecting a small, consented local dataset and examining handcrafted biometric descriptors with classical machine-learning classifiers. It has no deep neural network, remote inference service, production identity store, or integrated biometric sensor.

### What happens in a normal verification flow

1. An operator creates a participant and confirms consent.
2. The operator uploads repeated face, voice, and/or fingerprint samples. A capture session ID can associate face and voice samples for early fusion.
3. The server validates each upload, stores its original bytes locally, and records metadata in SQLite. It does **not** save a permanent extracted feature template at enrollment time.
4. Model training reopens the stored files and extracts features. It forms genuine pairs from samples with the same participant ID and impostor pairs from different participant IDs.
5. The current training code assigns whole participants to fit, validation, and test cohorts before forming pairs. It fits the scaler and classifier on fit pairs, selects a threshold on validation pairs, freezes that threshold, and reports results on test pairs.
6. During verification, the operator selects the claimed ID and submits a new capture. The server extracts its features, re-extracts features from each enrolled reference, compares the probe against those references, and uses the highest pair score for the decision.
7. A successful single-modality request is recorded in the `attempts` table. The frontend displays the API response; its camera, microphone, and fingerprint graphics do not themselves make identity decisions.

### Actual objectives and limits

- Demonstrate local consent-gated sample collection and deletion.
- Implement explainable, handcrafted face, voice, and fingerprint feature extraction.
- Train pairwise SVM or Random Forest classifiers and return decisions.
- Support face-plus-voice feature-level early fusion and sequential face/voice verification with an optional fingerprint stage.
- Provide a local React interface for enrollment, capture, model training, dataset counts, and results.

This is **not** an access-control product. There is no account login, server-side operator authorization, encryption-at-rest, anti-spoof/liveness check, validated biometric matcher, or real fingerprint sensor connection. Current samples are small and the saved face SVM has no test-set ranking signal.

## 2. Development history

### What can be confirmed

There is no `.git` directory in the inspected project root and no Git executable available in the current shell. Therefore there are no accessible commits, branches, tags, or commit timestamps from which to produce a source-control chronology. The folder and files establish the **current** design, not the order in which each file was first authored.

The conversation history confirms that the project began from an intentionally empty workspace and that the request was to build VeriSense from scratch. It also confirms the following broad stages, but not their exact commit dates or the order of individual file edits:

1. A FastAPI/SQLite backend and React/TypeScript frontend were created for a local biometric research prototype.
2. Handcrafted face, voice, and fingerprint descriptors and pairwise classical classifiers were added, along with enrollment, sample upload, verification, early fusion, and a sequential pipeline.
3. The frontend was revised repeatedly to follow a biometric HUD reference. The current active stylesheet is the dark midnight/royal-blue/cyan version with indigo voice accents. Screenshot text is not itself used as the application UI.
4. An ML audit reproduced a face SVM result with every test score tied. It found that the legacy EER selection returned the wrong endpoint for a tied ROC. The current training code adds a validation participant cohort, validation-only threshold selection, and interpolated EER calculation. Existing legacy model files were retained rather than overwritten during that audit.

### What the source tree confirms

The current source has a single FastAPI application module (`backend/app/main.py`), a feature module, a pair-verification/training module, and three backend test modules. The React app has a central `App.tsx`, a dashboard component, browser camera/microphone/fingerprint HUD components, and a hierarchical pipeline component. Separate frontend routes or backend router packages are not present.

The existing README still describes the old four-participant/two-way training rule and recommends `py -3.11`; those instructions do not match the current training code or the Python launcher state on this machine. The current requirement is at least six participants per trained modality, and the `python` command here is Python 3.13.3. The README was not changed as part of this audit.

## 3. Project structure

```text
VeriSense/
├── .env.example                  Example environment values; not auto-loaded by the backend
├── .gitignore                    Excludes data, model files, local DB, venv, node_modules, build output
├── README.md                     Setup and overview; some training/environment commands are stale
├── backend/
│   ├── requirements.txt          Python runtime and test dependencies
│   ├── app/
│   │   ├── __init__.py           Python package marker
│   │   ├── config.py             Data paths, upload limit, CORS origins, directory creation
│   │   ├── database.py           SQLite connection helper and table initialization
│   │   ├── features.py           Face, voice, fingerprint descriptors and early-fusion normalization
│   │   ├── main.py               FastAPI app, request validation, persistence, API operations
│   │   └── verification.py       Pair building, participant split, training, thresholds, metrics, inference
│   └── tests/
│       ├── test_api.py           Health, consent, and route-order checks
│       ├── test_features.py      Invalid-input and fusion-vector checks
│       └── test_verification.py  Pair symmetry, split, training, threshold, EER, missing model checks
├── data/                         Local runtime data; ignored by Git
│   ├── samples/                  12 UUID-named original binary sample files in this snapshot
│   ├── models/
│   │   ├── face_random_forest.joblib  Saved legacy face/RF model and old result object
│   │   └── face_svm.joblib            Saved legacy face/SVM model and old result object
│   └── verisense.sqlite3         Participant, sample, and attempt metadata
├── docs/
│   ├── API_DOCUMENTATION.md      Short route notes
│   ├── DATASET_GUIDE.md          Consent and collection notes
│   ├── EVALUATION_FAR_FRR.svg    Historical face/SVM threshold plot
│   ├── EVALUATION_REPORT.md      Prior ML audit and SVM result
│   ├── EVALUATION_RF_ROC.svg     Reconstructed historical face/RF ROC plot
│   ├── EVALUATION_ROC.svg        Historical face/SVM ROC plot
│   ├── ML_METHODOLOGY.md         Descriptor and split notes
│   ├── PROJECT_WALKTHROUGH.md    This repository walkthrough and implementation audit
│   ├── SYSTEM_ARCHITECTURE.md    Local application architecture and privacy notes
│   └── USER_GUIDE.md             Short usage steps
└── frontend/
    ├── index.html                Vite HTML entry point and page title
    ├── package.json              Scripts and direct JavaScript dependencies
    ├── package-lock.json         Locked JavaScript dependency tree
    ├── tsconfig.json             Strict TypeScript and React JSX configuration
    ├── vite.config.ts            React plugin and dev port 5173
    └── src/
        ├── api.ts                Axios base URL, user type, sample upload helper
        ├── App.tsx               Navigation, shared React state, page forms, API calls
        ├── main.tsx              React root and stylesheet imports
        ├── style.css             Shared component styles and responsive layout
        ├── reference-theme.css   Active blue HUD palette and dashboard overrides
        ├── vite-env.d.ts         Vite environment typing
        └── components/
            ├── BiometricHUD.tsx  Camera, microphone recorder/waveform, fingerprint artwork
            ├── DashboardPage.tsx Dashboard metrics, event list, chart and scanner panels
            └── PipelineConsole.tsx Face→voice→optional-fingerprint UI and API response trace
```

The tree omits generated Python bytecode and `frontend/node_modules`. The runtime directory is present locally but ignored by `.gitignore`; raw samples and model files should not be committed. There is no separate `routers/`, `services/`, ORM model, migrations, command-recognition package, user-authentication module, or frontend test directory.

## 4. Frontend

### Application structure and state

This is a React 18 + TypeScript single-page application bootstrapped with Vite. It does not use React Router: `App.tsx` stores the current page in React state, so navigation changes the view without changing the URL. The application-level state includes dashboard data, participants, saved-model listing, per-user capture session IDs, captured face/voice files, selected verification modality, API status, busy state, notice text, and latest result.

On startup, the app requests `/api/dashboard`, `/api/users`, and `/api/models` in parallel, then repeats this refresh every 15 seconds. If the request group fails, the API status becomes offline. Axios uses `VITE_API_URL` if supplied, otherwise `http://127.0.0.1:8000/api`.

### Pages that actually exist

| UI page | What it does | Inputs/actions | Backend connection and actual limits |
|---|---|---|---|
| **Dashboard / Overview** | Shows enrolled-user, sample, request, and accepted-decision counts; recent activity; pair-score area chart; API state; face camera preview; voice input panel; fingerprint illustration; multi-factor stage illustration. | Refresh; filter the most recent activity by ID/modality; start/capture camera; record microphone audio; open Verify or Pipeline. | Counts/events come from `GET /api/dashboard`; models and users are fetched separately. Chart uses the recent backend attempt scores. Dashboard camera/mic captures stay in browser state and do not submit a verification request by themselves. Fingerprint and the four `NOT RUN` pipeline nodes are explicitly illustrative. |
| **Enrollment** | Creates pseudonymous participants and shows participant sample counts. | ID, display name, required consent checkbox; upload face/voice/fingerprint files; start a new in-memory session ID; delete a participant after browser confirmation. | `POST /api/users`, `POST /api/samples/{modality}`, `GET /api/users`, `DELETE /api/users/{user_id}`. Upload returns extractor quality metadata. Error handling exists for create/upload, but the delete click handler does not catch/display API errors. |
| **Verify** | Shared form for single face, voice, fingerprint, or face+voice early fusion. Shows capture widgets and a result panel. | Claimed participant, modality, SVM/RF choice, image/audio upload; optional webcam frame or microphone recording. Fusion needs both files. | `POST /api/verify/{face|voice|fingerprint}` or `/api/verify/fusion`. Results and scores come from API. Face and voice widgets are both displayed regardless of selected modality. Fingerprint requires an uploaded image; no device API exists. |
| **Pipeline / Multi-Factor** | Configures sequential face then voice checks and optional fingerprint as a third factor. Shows per-stage status and final decision. | Claimed participant, captured/uploaded face and voice, optional fingerprint checkbox and image. | `POST /api/verify/hierarchical`. Returned stage results determine the UI. It is sequential AND policy, not a single fused model. Live camera/mic data is captured locally first; it is sent only when the user submits. |
| **Model lab / “Analytics” sidebar item** | Shows training cards for face, voice, fingerprint, and feature-level face+voice fusion; shows summary metrics after a training response. | Train SVM or Random Forest per modality/fusion. | `POST /api/train/{modality}?algorithm=...`, then refreshes models. Current text in `App.tsx` says two participants, but the backend now requires six. Current four-person face data cannot train with the updated protocol. There is no experiment comparison chart or export control. |
| **Dataset** | Lists enrolled participants, per-modality sample counts, and the consent flag. | No export, label editing, or dataset editing controls. | `GET /api/users`. It is a view of local metadata, not a dataset export or curation workflow. |
| **Privacy / Settings** | Displays static privacy, prototype, and sensor-limitation text and a button back to Enrollment. | “Manage consented participants and delete data” navigates to Enrollment. | No settings API, account settings, encryption toggle, retention scheduler, permission manager, or authentication configuration is present. |

There is **no separate** Face Verification page, Voice Verification page, Fingerprint page, Voice Command Center, Experiment Comparison page, or dedicated Multimodal Verification route. Face, voice, and fingerprint are modes in the shared Verify page; the hierarchy is Pipeline; Early Fusion is one Verify mode.

### Design and animation

- `style.css` establishes Segoe UI/Inter/system body text and Cascadia Code/Consolas technical labels. `reference-theme.css` is imported after it and overrides the active theme.
- Active visual colors are near-black/navy backgrounds, blue/cyan borders and scanner accents, silver-white text, muted blue/indigo secondary graphics, plus green/red for status states. Key active variables are `--bg:#000817`, `--panel:#06152d`, `--panel2:#081d3a`, `--line:#193c68`, `--blue:#087de1`, `--cyan:#00c8ff`, `--purple:#8248ec`, `--muted:#8298b6`, `--green:#13e2a0`, and `--red:#ff496d`. `reference-theme.css` has the active palette; some older CSS declarations remain beneath it in `style.css` and are overridden.
- Layout uses the left sidebar, upper dashboard/face region, and three lower scanner panels. CSS contains responsive rules at 1300, 1200, 1050, 850, 760, and 560 px across both stylesheets; the active overrides specifically stack the top area under 1050 px, change the sidebar/panels under 760 px, and the base body has a 360 px minimum width.
- Framer Motion is used for page transitions, metric card entrances, the fingerprint rings/laser, pipeline stage-link changes, result transitions, and pending indicators.
- Face guide and fingerprint are SVG. The face is a wire guide and landmark dots are fixed decorative alignment marks; there is no frontend face detector or landmark model. The fingerprint is artwork; there is no fingerprint reader or live scan.
- The audio waveform is drawn on Canvas from an `AnalyserNode` connected to the real microphone stream. It is an amplitude visualization, not speaker recognition or command classification.
- Three.js is not installed or used.

### Camera and microphone behavior

`FaceCapture` calls `navigator.mediaDevices.getUserMedia` for a front camera, shows the live video, and draws one frame to a canvas to create a JPEG `File`. It stops tracks when stopped or the component unmounts. Camera permission errors are displayed and file upload remains an alternative. Its scanline, box and dots do not detect or authenticate a face.

`VoiceCapture` gets microphone permission, visualizes time-domain samples with Canvas, and records using `MediaRecorder`. On stop it decodes the recording and writes channel 0 as a 16-bit PCM WAV blob. In Verify/Pipeline, the captured file is sent only when the user submits the verification form. On Dashboard it is local-only and the button takes the user to Verify. Real device use was not tested during this repository audit.

### Frontend placeholders and incomplete UI

- Fingerprint HUD: animated SVG only, labeled sensor not connected.
- Dashboard pipeline row: static `NOT RUN` states, not linked to stage API results.
- Dashboard face and voice: real browser capture, but no automatic submission or live identity decision.
- Camera alignment marks: visual guide only, not landmarks or liveness.
- Sidebar “Analytics”: opens Model lab; it is not an analytics/experiment-comparison page.
- Privacy settings are mostly explanatory text, not configurable settings.
- No speech-command button, export-result button, precision/recall/F1 display, ROC explorer, or experiment comparison view exists.

## 5. Backend and API

### Architecture

FastAPI is created in `backend/app/main.py`. The module contains all route functions and orchestration; it does not define separate APIRouter modules or service classes. On application startup, the lifespan calls `init_db()`. Feature code is in `features.py`, training/inference code in `verification.py`, SQL schema/connection code in `database.py`, and paths in `config.py`.

The app uses a Pydantic `ParticipantIn` request model for participant creation. Other request parameters use FastAPI path, query, form, and file declarations. Response bodies are mostly ordinary Python dictionaries/lists rather than declared response schemas. No background task queue or scheduled backend job exists.

### API reference

All routes below are under `http://127.0.0.1:8000`. The `/api` prefix is used for application routes.

| Method | Endpoint | Request | Successful response / behavior | Status |
|---|---|---|---|---|
| GET | `/api/health` | None | `{status:"ok", processing:"local", deep_learning:false}` | Implemented; covered by test |
| POST | `/api/users` | JSON: `user_id`, `display_name`, `consent:true` | Created participant ID/name and consent flag; 201 | Implemented; consent-false rejection tested |
| GET | `/api/users` | None | Array of IDs, display names, enrollment times, and face/voice/fingerprint sample counts | Implemented |
| DELETE | `/api/users/{user_id}` | Path ID | Deletes participant, linked sample rows/files, its attempts, and all model artifacts; returns deletion confirmation | Implemented; destructive behavior not automated-tested here |
| POST | `/api/samples/{modality}` | Multipart: `user_id`, optional `session_id`, `file`; modality is face/voice/fingerprint | Sample ID, user ID, modality, quality summary; 201 | Implemented; successful upload not covered by automated test |
| POST | `/api/train/{modality}?algorithm=svm\|random_forest` | Path modality face/voice/fingerprint/fusion; query algorithm | Train result, threshold, accuracy/AUC/FAR/FRR/EER, confusion counts, trial counts, score/ROC data | Implemented; synthetic SVM path tested; current real data insufficient |
| POST | `/api/verify/{modality}` | Multipart: `user_id`, optional `algorithm`, `file`; modality face/voice/fingerprint | Attempt ID, claimed ID, modality/model, score, threshold, accepted flag, quality and explanation; saved to attempts | Implemented; successful end-to-end request not tested |
| POST | `/api/verify/fusion` | Multipart: `user_id`, optional algorithm, `face_file`, `voice_file` | Combined-feature decision, score, threshold and per-modality quality | Implemented; no usable multi-participant fusion model currently |
| POST | `/api/verify/hierarchical` | Multipart: `user_id`, `face`, `voice`, optional `face_algorithm`, `voice_algorithm`, `fingerprint_required`, optional `fingerprint` | Overall accepted flag, policy, ordered stage statuses/results | Implemented; real workflow not verified with current data |
| GET | `/api/dashboard` | None | Counts, last eight attempts, success/failure totals, `metrics:null` | Implemented; response currently says `models_trained:[]` regardless of actual model files |
| GET | `/api/models` | None | List built from `.joblib` filenames | Implemented |

FastAPI also provides `/docs`, `/redoc`, and `/openapi.json`. There is no custom API root page at `/`.

### Validation and errors

- Participant IDs are 1–80 characters and constrained to letters, numbers, `_`, and `-`; display names are 1–120 characters. Consent must be true to create a participant.
- Unknown sample modality returns 404; a missing/unconsented participant returns 404; duplicate IDs return 409; oversize uploads return 413; unsupported/corrupt/low-quality media generally returns 422.
- The byte limit is 12 MiB per upload. The code reads at most limit + 1 before rejecting.
- A missing trained model returns 409 during verification. A participant with no reference samples or an invalid reference set returns 422.
- CORS allows the two localhost development origins by default. This is not authentication or authorization.
- Several broad `except Exception` blocks convert extractor failures to 422 or silently skip a sample/reference during training/inference. That makes some invalid data fail closed but can hide the distinction between bad media and programming errors.

### Security and authorization

There is no login, password, session, bearer token, role, operator authorization, rate limiting, or access-control policy. `user_id` in a request is a claimed participant identity, not proof of an authenticated operator. Consent is captured at participant creation and stored as a boolean, but no signed consent document or audit trail of consent withdrawal is implemented. Use only on a trusted local machine with consented research data.

## 6. Database and data management

### Technology and tables

The database is SQLite at `data/verisense.sqlite3` by default. It is initialized on FastAPI lifespan startup with `CREATE TABLE IF NOT EXISTS`; there is no migration framework.

| Table | Important columns | Relationship/purpose |
|---|---|---|
| `participants` | `user_id` primary key, `display_name`, `consent`, `enrolled_at` | One row per enrolled participant. Consent is constrained to 0/1. |
| `samples` | `sample_id` primary key, `user_id`, `modality`, `session_id`, `captured_at`, `path`, `quality` | Foreign key to `participants`; `ON DELETE CASCADE`; modality constrained to face/voice/fingerprint. `quality` is a JSON string. |
| `attempts` | `attempt_id`, `user_id`, `modality`, `model`, `accepted`, `score`, `threshold`, `created_at`, `explanation` | Audit-like record of successful verification stage requests. `user_id` is not declared as a foreign key. |

`connect()` enables SQLite foreign keys and commits on normal context exit. It closes the connection in `finally`.

### Files, metadata, and deletion

Original uploaded bytes are saved as UUID-named `.bin` files under `data/samples/`; the random file name avoids exposing the participant ID in the path. SQLite stores the path and quality summary. Extracted features are recalculated when training or verifying rather than saved as biometric templates. Trained sklearn pipelines and result objects are serialized with joblib under `data/models/`.

On participant deletion, the API reads associated sample paths, explicitly deletes matching attempts and participant metadata, relies on cascade for sample rows, removes sample files, and deletes every `.joblib` model because any artifact may have used that participant. The operation is not wrapped in a filesystem/database transaction; file deletion can therefore fail after DB changes. Model deletion is global, not limited to a participant’s modality.

Data is local and excluded from Git, but files/database/model artifacts are **not encrypted**. No backup, anonymization, expiration, or retention workflow exists. `.env.example` points `VERISENSE_DATA_DIR` at `./backend/data`, while the default config points at project-root `data/`; the example file is not automatically loaded by the backend. Relative overrides resolve against the process working directory.

### Current local dataset inventory

These are metadata counts from the SQLite database, not a claim about biometric quality:

| Pseudonymous participant ID | Face samples | Voice samples | Fingerprint samples |
|---|---:|---:|---:|
| `111` | 4 | 2 | 0 |
| `2` | 2 | 0 | 0 |
| `3` | 2 | 0 | 0 |
| `4` | 2 | 0 | 0 |
| **Total** | **10** | **2** | **0** |

There are four participant rows, 12 sample files, zero verification attempts, and two saved face model artifacts. Face/voice samples have six matching same-user/session joins in the DB, but all voice samples belong to only one participant, so those joins do not form a multi-participant fusion training set. The application accepts local team uploads; there is no packaged public dataset or external dataset loader.

## 7. Machine learning implementation

### What verification means here

The system is a pair classifier. It builds a feature vector for a pair of samples and labels it `1` if both belong to the same participant, or `0` if they belong to different participants. During inference it compares a claimed participant’s probe to that participant’s references. It does not identify the person by ranking all enrolled identities.

For two modality feature vectors `a` and `b`, `verification.pair()` concatenates:

1. `abs(a - b)` (per-coordinate differences),
2. `a * b` (per-coordinate products), and
3. their cosine similarity (one scalar; zero if either norm is zero).

So the classifier input dimension is `2 * feature_dimension + 1`.

With the current descriptors, pair vectors have 16,221 face values, 89 voice values, 45 fingerprint values, and 16,309 early-fusion values.

### Face verification

1. OpenCV decodes input bytes as grayscale. Invalid images are rejected.
2. OpenCV’s bundled frontal-face Haar Cascade runs with scale factor 1.1, 5 neighbors, and minimum size 48×48. If more than one face is found, the largest box is selected.
3. The crop is resized to 128×128 and histogram-equalized. There is no landmark-based alignment, eye normalization, face embedding network, liveness check, or spoof defense.
4. HOG uses 9 orientations, 8×8 pixels per cell, 2×2 cells per block, and L2-Hys normalization. A 128×128 image has 15×15 blocks, 36 values per block, hence **8,100 HOG features**.
5. Uniform LBP uses 8 neighbors and radius 1. Its 10-bin density histogram is appended, for **8,110 face features** total.

There is no extra L2 normalization of the complete face vector. HOG has its configured block normalization; LBP is represented as a density histogram; pair-feature scaling happens later in the training-only `StandardScaler`.

At training, the face descriptor is extracted again from each stored face file. At verification, the same extractor is applied to the probe and every stored reference belonging to the claimed ID. There is no separate per-user averaged template; each reference pair gets a score and the maximum score is compared to the model threshold.

### Voice verification

1. SoundFile decodes supported audio bytes to float32 and always-2D form; channels are averaged to mono.
2. SciPy `resample_poly` converts non-16-kHz audio to 16 kHz. Duration must be 0.8–20 seconds and peak amplitude must be at least 0.008.
3. The full waveform is normalized by its peak. There is **no silence segmentation/removal**; the check only rejects quiet whole recordings.
4. Librosa computes 20 MFCCs with FFT size 512 and hop length 160; their mean and standard deviation give 40 numbers.
5. ZCR and RMS use frame length 512/hop 160; mean and standard deviation for each add four values. Total: **44 voice features**.

The same extractor is called on stored enrollment files and probes. It is not a speaker embedding model, speech recognizer, or command classifier. The current data has only two voice samples for one participant, so voice model training under the participant-disjoint protocol is not possible.

Audio preprocessing includes amplitude peak normalization, but there is no per-speaker feature-vector normalization before the pair representation. StandardScaler is applied later to pair columns using only training pairs.

### Fingerprint verification

1. OpenCV decodes grayscale, resizes to 192×192, and applies CLAHE (clip limit 2, grid 8×8).
2. Four Gabor kernels at orientations 0°, 45°, 90°, and 135° filter the image. Mean, standard deviation, and mean absolute response for each orientation yield 12 numbers.
3. Uniform LBP (8 neighbors, radius 1) yields a 10-bin density histogram.
4. Total: **22 fingerprint features**, then the same generic pair vector and SVM/RF options can be used.

There is no skeletonization, ridge tracing, minutiae detection, minutiae matching, scanner integration, quality standard, or sensor API. The implementation is a coarse image-texture descriptor and has no samples in the current dataset.

The descriptor has no final L2 normalization; only the LBP histogram is density-normalized and the later pair columns pass through the training-only StandardScaler.

### Feature scaling and classifiers

`make_pipeline(StandardScaler(), classifier)` ensures the scaler is fitted only on training pairs and applies the same transform later. New training accepts `svm` or `random_forest`:

- **SVM:** scikit-learn `SVC` with its default RBF kernel, `class_weight="balanced"`, seed 42, and `probability=False`. The current code maps the decision function through a sigmoid to obtain a bounded monotonic score. That is **not calibrated probability**. Existing older SVC artifacts with `probability=True` are handled using their class-1 `predict_proba` scores so their old threshold retains its meaning.
- **Random Forest:** 200 trees, `class_weight="balanced"`, seed 42. Its class-1 predicted probability is used as the match score.
- Class weighting affects model fitting; it does not rebalance the test cohort or make its small metrics statistically reliable.

### Early fusion: feature-level, not score-level

Early fusion independently L2-normalizes the face and voice feature vectors, then concatenates them before any pair construction/classifier. With current descriptors its input has `8,110 + 44 = 8,154` values. A fused pair has `2 × 8,154 + 1 = 16,309` values. StandardScaler and one SVM or RF then operate on the fused pair representation.

Fusion rows are formed by a SQL join requiring both matching `user_id` **and** matching `session_id`; this prevents pairing a participant’s unrelated-session face and voice samples. This is true feature-level fusion. There is no score averaging or separate face-score/voice-score fusion model. In verification, the claimed participant must have same-session enrolled face/voice references, and the uploaded probe must contain both modalities.

### Hierarchical verification

`POST /api/verify/hierarchical` executes distinct single-modality checks:

1. Face is verified first. If rejected, the call returns a rejected decision and does not call voice.
2. If face passes, voice is verified. If voice rejects, the policy rejects.
3. If `fingerprint_required=true`, fingerprint must be supplied and verified with the SVM model. A missing sample, missing model, or failed fingerprint returns rejection. Otherwise fingerprint is explicitly skipped.
4. The policy is face **AND** voice, with optional **AND** fingerprint. The overall `accepted` flag is returned with stage-level responses.

Each successful underlying `verify()` call records an attempt. A missing voice model/reference can raise an HTTP error rather than produce a complete stage result. The hierarchy uses separate modality model thresholds; it is not early fusion. Actual face/voice/fingerprint pipeline success is **NOT VERIFIED** with current data.

### Speech commands

**NOT IMPLEMENTED.** There is no command list, speech-to-text, command feature extractor, command classifier, permission mapping, verification-bound session, authorization layer, or predefined action executor. MFCC/ZCR/RMS features are only used for voice identity-pair experiments.

## 8. Training, split, and current dataset

### Current training code

1. `main.feature_rows()` reads raw samples by modality and extracts vectors with the corresponding extractor. Samples that raise an exception are silently skipped. Fusion uses its separate same-user/same-session join.
2. `train()` groups valid feature rows by participant. Every participant in a modality must have at least two valid samples.
3. `split_participants()` sorts unique IDs, shuffles them using NumPy `default_rng(42)`, and reserves disjoint cohorts before pair construction. At least six participants are required: two or more for training, two or more for validation, and two or more unseen for testing. The split is approximately 60% train with the remaining participants divided across validation/test, while preserving two minimum per validation and test.
4. Genuine and impostor pair rows are created within each cohort only. Thus no participant is shared among train, validation, and test pair sets.
5. StandardScaler and classifier are fit only on training pairs.
6. Candidate thresholds include unique validation scores, intervening midpoints, and thresholds just below/above the score range. The selected threshold minimizes validation `(FAR + FRR) / 2`; ties prefer lower FAR, then a higher/stricter threshold.
7. The threshold is fixed before test scores are calculated. Test predictions, confusion counts, accuracy, FAR, FRR, AUC, interpolated EER, ROC points, and score distributions are then computed.
8. A successful run saves a joblib artifact in `data/models/` and writes JSON/Markdown results under `data/reports/`.

### Does it meet the requested two-train/two-unseen-evaluation requirement?

The **current code** satisfies participant separation but adds a validation cohort as required for threshold calibration. With exactly six eligible participants the split has two train, two validation, and two untouched test participants. With more participants the training cohort may be larger. The old artifacts were trained using the legacy two-way split (two training, two evaluation) and a fixed 0.5 threshold; they do not demonstrate validation calibration.

The **current data** does not satisfy current training prerequisites: only four people have face samples; just one has voice samples; no one has fingerprint samples. Therefore a new compliant train/validation/test result cannot be produced without adding participants. At least two valid samples per participant and at least six participants are required per modality. For face/voice fusion, repeated same-session pairs must exist for multiple participants.

### Existing data and artifacts

- Dataset source: files uploaded locally through the UI; no external/public dataset is present.
- IDs and per-modality counts are listed in [Database and data management](#current-local-dataset-inventory).
- `data/models/face_svm.joblib` and `face_random_forest.joblib` contain legacy model pipelines, threshold 0.5, and their old summary results. No voice, fusion, or fingerprint model file exists.
- Model artifacts do not include a reliable training timestamp. The current database has zero verification attempts.
- The new training code stores train/validation/test participant IDs in newly written joblib artifacts. The old artifacts do not contain the new validation split metadata.

## 9. Evaluation results and diagnostics

### Reproducibility and scope

The saved legacy face artifacts were inspected, and their test scores were recomputed from the current face sample files using the legacy deterministic two-way split. The split reconstruction gives training IDs `4`,`3` and evaluation IDs `2`,`111`; this membership was derived from the deterministic shuffle and is **not stored in the old result object**. Both models have 6 training pair rows and 15 evaluation pair rows, comprising 7 genuine and 8 impostor trials. The SVM result matches the previously reported 53.33%/50%/0%/100% result exactly.

These are historical results from the legacy artifacts, not a fresh run of the current three-way training path. The current path correctly rejects four participants because it cannot create independent train, validation, and test cohorts. No model was retrained or tuned on the evaluation people during this audit.

### Saved face SVM result

| Metric | Saved result at threshold 0.5 |
|---|---:|
| Accuracy | 53.33% (8/15) |
| AUC | 50.00% |
| FAR | 0.00% (0/8 impostor accepts) |
| FRR | 100.00% (7/7 genuine rejects) |
| Stored EER (legacy nearest-ROC-point calculation) | 100.00% |
| Corrected interpolated EER from recomputed scores | 50.00% |
| Stored threshold | 0.5 |
| EER threshold | Approximately 0.436901; no empirical threshold realizes the interpolated operating point |

**Confusion matrix** (rows are actual, columns are predictions; genuine is the positive class):

|  | Predicted impostor | Predicted genuine |
|---|---:|---:|
| Actual impostor | TN = 8 | FP = 0 |
| Actual genuine | FN = 7 | TP = 0 |

Every genuine and impostor trial scored exactly `0.4369010708`; the SVM predicts every test trial as impostor at 0.5. Precision is mathematically undefined because it predicted no genuine trials (zero under a `zero_division=0` reporting convention); recall is 0%; F1 is 0%. Precision/recall/F1 are not produced by the training code; these values are derived from the confusion counts here.

The old EER implementation selected `fnr[argmin(abs(fnr-far))]`. With all scores tied the ROC has only endpoints `(FAR=0, FRR=1)` and `(FAR=1, FRR=0)`, both equally distant from equality; it selected the first endpoint and reported 100%. Linear interpolation gives 50%, but no threshold can split the tied scores. The corrected number diagnoses the metric bug; it does **not** fix model performance.

![Reconstructed legacy SVM ROC](EVALUATION_ROC.svg)

| SVM threshold region | FAR | TPR/recall | FRR |
|---|---:|---:|---:|
| Greater than 0.4369010708 | 0% | 0% | 100% |
| At or below 0.4369010708 | 100% | 100% | 0% |

![Reconstructed legacy SVM FAR/FRR curve](EVALUATION_FAR_FRR.svg)

### Other saved face result: Random Forest

The second stored artifact is also legacy face evaluation at threshold 0.5:

| Metric | Saved/reconstructed result |
|---|---:|
| Accuracy | 60.00% (9/15) |
| AUC | 63.39% |
| FAR | 0.00% (0/8) |
| FRR | 85.71% (6/7) |
| EER in artifact / corrected interpolation | 42.86% / 42.86% |
| Approximate interpolated EER threshold | 0.425714 (not stored in old artifact) |
| Threshold used for the confusion matrix | 0.5 |
| Confusion matrix | TP=1, TN=8, FP=0, FN=6 |
| Precision / recall / F1 | 100% / 14.29% / 25.00% (derived, not emitted by training code) |

The RF’s genuine scores were `[0.395, 0.565, 0.385, 0.485, 0.415, 0.480, 0.440]`; impostor scores were `[0.420, 0.455, 0.370, 0.415, 0.415, 0.430, 0.395, 0.450]`. This gives a modest ranking advantage on this tiny holdout, but at 0.5 it still rejects six of seven genuine pairs. It is not evidence of generalizable performance.

![Reconstructed legacy Random Forest ROC](EVALUATION_RF_ROC.svg)

| Threshold | FAR | TPR | FRR |
|---:|---:|---:|---:|
| Above 0.565 | 0.0000 | 0.0000 | 1.0000 |
| 0.565 | 0.0000 | 0.1429 | 0.8571 |
| 0.485 | 0.0000 | 0.2857 | 0.7143 |
| 0.480 | 0.0000 | 0.4286 | 0.5714 |
| 0.455 | 0.1250 | 0.4286 | 0.5714 |
| 0.450 | 0.2500 | 0.4286 | 0.5714 |
| 0.440 | 0.2500 | 0.5714 | 0.4286 |
| 0.430 | 0.3750 | 0.5714 | 0.4286 |
| 0.420 | 0.5000 | 0.5714 | 0.4286 |
| 0.415 | 0.7500 | 0.7143 | 0.2857 |
| 0.395 | 0.8750 | 0.8571 | 0.1429 |
| 0.385 | 0.8750 | 1.0000 | 0.0000 |
| 0.370 | 1.0000 | 1.0000 | 0.0000 |

The legacy RF result’s discrete EER happens to agree with the interpolated value for this curve. Its EER operating point is not its stored verification threshold; the actual accept/reject result above uses 0.5.

### What can and cannot be concluded

- The reported SVM results are reproducible from the stored artifact and current face data. AUC 0.50 and tied scores show no genuine/impostor ranking information on this holdout.
- FAR 0% and FRR 100% are explained by all scores being below the fixed 0.5 threshold. The model rejects all pairs, so it accepts no impostors and rejects every genuine trial.
- The old threshold was not calibrated on a validation set. The present training code corrects that design, but a validation-selected threshold and new test metrics are **NOT VERIFIED** because there are only four face participants.
- The current new training result includes accuracy, AUC, FAR, FRR, EER, confusion counts and ROC/score information. It does not calculate precision, recall, F1, confidence intervals, or a timestamp. Dashboard metrics are not model evaluation; attempts count runtime decisions.
- Stored old SVM/RF EER values were calculated with the old nearest-discrete-point implementation. SVM EER is demonstrably wrong for tied scores; RF’s current reconstructed interpolated value is unchanged.
- No genuine/impostor voice, fusion, or fingerprint evaluation result exists in the saved model directory.

## 10. Four bonus features

### Bonus 1: Verification-based speech command system — **NOT IMPLEMENTED**

- **Required:** recognize a bounded command vocabulary, verify speaker identity, bind authorization to a session, check user permissions, and execute only predefined actions.
- **Actual files/APIs:** none. Voice identity descriptors exist in `features.py`; `/api/verify/voice` only returns an identity-pair decision.
- **How to use/test:** no command UI, API, commands, permission store, session, or action execution exists; it cannot be tested as a command system.
- **Limits:** the existence of MFCC features does not implement speech recognition.

### Bonus 2: Real-time face and voice verification — **PARTIALLY IMPLEMENTED**

- **Actual:** `BiometricHUD.tsx` accesses camera/microphone, captures a frame/recording, draws an alignment guide/waveform, and supplies a file to Verify or Pipeline. Backend face/voice decisions happen after explicit submission.
- **Relevant API:** `/api/verify/face`, `/api/verify/voice`, and `/api/verify/hierarchical`.
- **How to use:** on Verify or Pipeline allow camera/mic access, capture/stop to attach input, select participant, and submit. Upload is an alternative.
- **Not implemented:** frame/audio streaming to backend, continuous verification, face landmark detector, liveness, in-stream voice identity decision, or realtime biometric match status.
- **Testing:** build passed; physical browser devices and full capture-to-backend flow are **NOT VERIFIED**.

### Bonus 3: Custom team dataset collection — **PARTIALLY IMPLEMENTED**

- **Actual:** consent-gated participant creation, local image/audio upload, session IDs, sample counts, extractor quality metadata, list and delete flows. `data/samples` and SQLite hold the current team data.
- **Relevant APIs:** `/api/users`, `/api/samples/{modality}`, `GET /api/users`, `DELETE /api/users/{user_id}`.
- **How to use:** Enrollment → create ID/name and consent → upload repeated files per modality; use “New session” when needed. Dataset page shows counts.
- **Not implemented:** consent document/signature storage, export/download, bulk import, labeling/quality review tools, anonymization, or retention management. Current sample dataset is tiny; happy-path uploads and deletion were not automated-tested.

### Bonus 4: Fingerprint verification — **PARTIALLY IMPLEMENTED**

- **Actual:** image input, CLAHE, Gabor response statistics, LBP histogram, generic pair construction, SVM/RF training option, single-modality verify endpoint, and optional hierarchical stage.
- **Relevant files/APIs:** `features.py`, `verification.py`, `/api/samples/fingerprint`, `/api/train/fingerprint`, `/api/verify/fingerprint`, and optional fingerprint in `/api/verify/hierarchical`.
- **How to use:** import a scanner image in Enrollment and Verify; no sensor connection is assumed.
- **Not implemented:** built-in reader access, skeletonization, minutiae, validated ridge matching, or liveness. There are zero fingerprint samples and no fingerprint model, so end-to-end operation is **NOT VERIFIED**.

## 11. How to use VeriSense

These are steps supported by the current implementation. Successful model training requires enough real data and is not possible with the present four-person face set.

1. **Start the backend** using the PowerShell command in [Installation](#12-installation-and-execution). Keep that terminal open.
2. **Start the frontend** in a second terminal. Open `http://127.0.0.1:5173/`.
3. **Check the API state** in the dashboard. “API OFFLINE” means the frontend cannot complete its API refresh; confirm the backend terminal and URL.
4. **Create participants:** open Enrollment, enter a pseudonymous participant ID and display name, tick the consent checkbox, then choose **Create participant**. IDs accept letters, digits, underscore, and hyphen.
5. **Collect samples:** in the participant row choose the face, voice, or fingerprint file input. Use at least two valid captures per person and modality; use “New session” when starting a distinct capture session. For fusion, face and voice must share both participant and session ID. The server gives an error if an image/audio file fails extraction or quality checks.
6. **Check completeness:** Enrollment and Dataset show counts per modality. These counts do not guarantee that samples are valid or that there are enough participants for training.
7. **Train:** open the sidebar’s Model lab/Analytics item and choose SVM or Random Forest under a modality card. The API now requires at least six participants with two valid samples each for disjoint train/validation/test. Current face data has four, so a 422 insufficient-data response is expected. No model should be trained against evaluation participants to bypass this requirement.
8. **Face verification:** after a compatible saved model exists, go to Verify, choose the claimed participant, select Face and algorithm, capture/upload an image, then click Run verification. The result panel shows the API’s accept/reject, score, threshold, quality, and explanation.
9. **Voice verification:** select Voice and capture/upload audio, choose participant/algorithm, and submit. Backend accepts 0.8–20 seconds, needs non-quiet audio, and uses the same enrolled participant’s references. Current data cannot train voice.
10. **Early Fusion:** select Face + Voice early fusion, attach both files using the face/voice controls, select a participant, and submit. That participant must have same-session face/voice references and a trained fusion model. Current data cannot meet training requirements.
11. **Hierarchical:** open Multi-Factor/Pipeline, choose the participant, capture face and voice, and submit. To require the third factor, tick the fingerprint checkbox and choose an imported scanner image. Acceptance is face AND voice, and AND fingerprint if selected. Current local data cannot complete a validated run.
12. **Fingerprint:** in Verify choose Fingerprint and upload an image. There must be a trained fingerprint model and enrolled references; neither currently exists. The animated fingerprint art is not a data source.
13. **Speech commands:** unavailable; there is nothing to test in the current UI.
14. **Camera/microphone:** browser permissions can be granted on localhost; capture a frame/recording on Verify or Pipeline. Dashboard capture is only a local preview. Device operation was not tested in this audit.
15. **Analytics:** the sidebar’s Analytics item opens Model lab and displays a just-returned training metric summary. There is no separate analytics dashboard or comparative experiment view.
16. **Export:** no export button or report download is implemented. Successful new training writes a JSON/Markdown report under `data/reports/`; retrieve it from the local data folder outside the app.

## 12. Installation and execution

### Environment observed during this audit

| Tool/package | Observed version |
|---|---:|
| Python command | 3.13.3 |
| Python launcher `py -0p` | Reports no registered Python installations |
| Node.js | v24.12.0 |
| npm | 11.6.2 |
| FastAPI | 0.136.1 |
| Uvicorn | 0.46.0 |
| Pydantic | 2.13.3 |
| NumPy / SciPy | 2.2.4 / 1.16.3 |
| scikit-learn / scikit-image | 1.8.0 / 0.26.0 |
| OpenCV headless | 4.14.0.94 |
| SoundFile / librosa | 0.14.0 / 0.11.0 |
| React / React DOM | 18.3.1 / 18.3.1 |
| Vite / TypeScript | 6.4.5 / 5.7.3 |
| Framer Motion / Recharts | 14.10.0 / 2.15.4 |

These are the packages installed in the inspected environment. `requirements.txt` and `package.json` specify compatible ranges rather than pinning all exact versions. There is no `.venv` in the current tree; the tests used the `python` command’s environment. The project has not been verified on Python 3.11 specifically.

`package.json` does not declare a Node `engines` range. The observed Node 24/npm 11 installation built the current frontend successfully; other Node versions are not independently verified here.

### Windows 11 PowerShell setup

Use `python`, because the current `py` launcher reports no registered versions. In a new PowerShell terminal:

```powershell
Set-Location C:\Users\moham\Downloads\VeriSense
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
python -m uvicorn app.main:app --app-dir backend --reload
```

If PowerShell blocks activation, invoke the environment interpreter directly with `.\.venv\Scripts\python.exe` from the project root; for example: `.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload`.

In a second terminal:

```powershell
Set-Location C:\Users\moham\Downloads\VeriSense\frontend
npm install
npm run dev
```

Then open **http://127.0.0.1:5173/**.

### Environment variables and paths

- Default database/sample/model root: project `data/`, calculated from `config.py` relative to the source tree.
- `VERISENSE_DATA_DIR`: overrides the backend data root. It must be set in the backend process environment. `.env.example` is an example file, not automatically loaded by this code. Its `./backend/data` value differs from the default `./data` location when run from project root.
- `VERISENSE_ALLOWED_ORIGINS`: comma-separated backend CORS origins; defaults to `http://localhost:5173,http://127.0.0.1:5173`.
- `VITE_API_URL`: frontend Axios API base override; default is `http://127.0.0.1:8000/api`. Vite reads frontend environment files/shell variables, not the backend Python configuration.

For example, before starting a server from project root, an explicit data location can be set with `$env:VERISENSE_DATA_DIR = (Join-Path (Get-Location) 'data')`. Set `$env:VITE_API_URL = 'http://127.0.0.1:8000/api'` in the frontend terminal only if the default is unsuitable.

### URLs

- `http://127.0.0.1:5173/`: Vite-served React application.
- `http://127.0.0.1:8000/`: FastAPI server root; there is no custom landing route, so expect FastAPI’s not-found response.
- `http://127.0.0.1:8000/docs`: interactive Swagger/OpenAPI explorer.
- `http://127.0.0.1:8000/redoc`: generated ReDoc page.

### Troubleshooting

- **API OFFLINE / Network Error:** start Uvicorn, confirm it is on port 8000, and check `VITE_API_URL` and `VERISENSE_ALLOWED_ORIGINS`.
- **Training returns 422:** current code needs at least six participants with two successfully extracted samples each per modality. Dashboard sample totals alone do not prove validity.
- **No face detected:** upload a readable, front-facing image; Haar detection is sensitive to pose, lighting, and image size.
- **Audio rejected:** use supported audio, 0.8–20 seconds, non-quiet; microphone/browser permissions may be denied. Upload is an alternative.
- **No model / 409:** train a model first with sufficient data and the same modality/algorithm.
- **Camera or microphone unavailable:** allow browser permission on localhost; use the file upload controls where available.
- **Backend tests cannot import `app`:** run pytest from the `backend` directory, not project root (see [Testing](#13-testing-and-quality-assurance)).
- **Build access denied in restricted automation:** the normal sandbox build failed to resolve a parent path; the same build succeeded after running with workspace access. This was a test-environment permission issue, not a TypeScript/Vite compilation error.

## 13. Testing and quality assurance

### Existing tests

| File | Coverage |
|---|---|
| `backend/tests/test_api.py` | Health response, rejection of enrollment without consent, and fixed Fusion/Hierarchical route registration before the dynamic modality route. |
| `backend/tests/test_features.py` | Invalid bytes rejected by face/voice/fingerprint extractors; early fusion independently normalizes and concatenates vectors; empty fusion block is rejected. There are no successful face/audio/fingerprint feature fixtures. |
| `backend/tests/test_verification.py` | Pair shape/symmetry; deterministic train/validation/test participant disjointness; synthetic SVM training and metrics; insufficient participant rejection; tied-score EER interpolation; validation threshold selection; missing model fails closed. |

### Executed checks on 7 November 2026

- `python -m pytest -q` from `backend/`: **15 passed in 2.34 seconds**.
- `python -m pytest -q backend/tests` from the project root: **failed test collection** because `app` is not on `sys.path` from that working directory. This confirms the documented test command needs the backend working directory or a package/import-path adjustment.
- Read-only FastAPI smoke checks from `backend/`: `/api/health`, `/api/dashboard`, `/api/users`, `/api/models`, and `/openapi.json` each returned HTTP 200. No participant/sample rows were created by these GET requests.
- `npm run build` from `frontend/`: first run in the default restricted sandbox failed because esbuild could not access `../../..` while resolving the Vite config. The same build with approved workspace access completed: TypeScript succeeded and Vite transformed 2,481 modules; production build succeeded.
- Two saved model result objects were read without modifying them. Face SVM score/trial results were recomputed from local face files; Random Forest scores and ROC points were also recomputed. SVM matches the reported result. This is historical artifact reproduction, not validation of the revised training process.

### Not covered by tests

There are no tests for successful participant creation, sample upload/storage, deletion/cascade/file cleanup, actual HTTP train/verify responses, Random Forest training, early-fusion API, hierarchical acceptance/rejection, report-file writing, camera permission/capture, microphone recording/WAV conversion, responsive rendering, or a browser end-to-end journey. No frontend unit-test or browser-test script is configured. Those features are **NOT VERIFIED** beyond source inspection and build compilation.

## 14. Implementation gap analysis

| Requirement | Current implementation | Status | Evidence / file |
|---|---|---|---|
| Local participant enrollment and consent | Participant form, required consent, Pydantic validation, SQLite row | IMPLEMENTED; successful create flow not tested | `App.tsx`, `main.py`, `database.py` |
| Local face sample collection | Upload, Haar validation, original-file storage, HOG/LBP | IMPLEMENTED BUT NOT VERIFIED end-to-end | `features.py`, `/api/samples/face` |
| Face pair verification | Pair SVM/RF and max-over-references decision | IMPLEMENTED; saved SVM is poor and current three-way retraining blocked | `verification.py`, saved face artifacts |
| Voice sample collection and pair verification | Audio feature extractor, upload/record UI, pair models | PARTIALLY IMPLEMENTED; only one participant has voice samples | `features.py`, `BiometricHUD.tsx` |
| Fingerprint verification | Gabor/LBP descriptor and generic pair model routes | PARTIALLY IMPLEMENTED; no samples/saved model/hardware | `features.py`, `main.py` |
| Genuine/impostor pair construction | Same participant positive, different participant negative, split before pairs | IMPLEMENTED AND VERIFIED by synthetic unit test; real multi-cohort evaluation blocked | `verification.py`, test |
| Original two-train/two-test protocol | Present in legacy artifacts; current training now reserves validation as well | PARTIALLY SUPERSEDED; current dataset cannot satisfy new split | `verification.py`, model result metadata |
| Validation-only threshold calibration | Current code searches validation scores and freezes threshold before test scoring | IMPLEMENTED; no real-data run possible yet | `verification.py`, threshold test |
| Feature scaling without test leakage | StandardScaler is within pipeline fit on training pairs only | IMPLEMENTED; source inspected and synthetic training tested | `verification.py` |
| EER computation | Current code interpolates curve crossing; legacy tied SVM EER was wrong | FIX IMPLEMENTED AND UNIT-TESTED; old stored result retains legacy value | `verification.py`, `EVALUATION_REPORT.md` |
| Evaluation precision/recall/F1 and intervals | Not calculated in training response; some legacy values derived in this audit | NOT IMPLEMENTED in product evaluation | `verification.py` |
| Face + voice Early Fusion | Same-user/session feature join, per-modality L2 normalization, concatenation and one pair classifier | IMPLEMENTED; current data cannot train or verify across people | `features.py`, `main.py` |
| Hierarchical verification | Face then voice AND optional fingerprint | IMPLEMENTED; real factor chain not verified with current dataset | `main.py`, `PipelineConsole.tsx` |
| Real-time camera input | Browser stream and local frame capture, no detector/liveness | PARTIALLY IMPLEMENTED | `BiometricHUD.tsx` |
| Real-time microphone input | Browser recording and Canvas waveform, then explicit upload | PARTIALLY IMPLEMENTED; device path untested here | `BiometricHUD.tsx` |
| Verification-based voice commands | No speech recognition, permission/session system, or actions | NOT IMPLEMENTED | No command module/route/page |
| Custom local dataset collection | Consent-gated uploads, sessions, counts, delete | PARTIALLY IMPLEMENTED; no export/retention/anonymization | `main.py`, Enrollment/Dataset UI |
| Separate analytics/experiment comparison | Model Lab summary only; no comparison or export | NOT IMPLEMENTED | `App.tsx` |
| Settings/privacy controls | Static information and navigation to enrollment | PARTIALLY IMPLEMENTED | `App.tsx` |
| Authentication/authorization | No login or operator roles; claimed participant ID only | NOT IMPLEMENTED | `main.py` |
| Encryption/liveness/spoof defenses | None | NOT IMPLEMENTED | Source inspection, Privacy UI caveat |
| Frontend production build | TypeScript + Vite build | IMPLEMENTED AND VERIFIED | Build output 2,481 modules |
| Backend automated tests | 15 tests pass from `backend/` | IMPLEMENTED AND VERIFIED for covered cases only | `backend/tests/` |
| Current face SVM quality | Tied scores, AUC 0.50, rejects all at threshold 0.5 | POOR; not suitable for security use | `docs/EVALUATION_REPORT.md`, saved artifact |
| Documentation setup commands | README mentions Python 3.11 and four participants; neither matches observed/current setup | PARTIALLY OUTDATED | `README.md`; see this walkthrough |

### Highest-priority remaining work

1. Collect consented, repeated samples from more participants. Six is only the minimum to form cohorts; substantially more participants and sessions are needed for meaningful estimates and confidence intervals.
2. Run and preserve a fresh training/validation/test evaluation with the updated code; report each modality separately and keep the final test cohort untouched.
3. Improve face/voice/fingerprint descriptors and quality controls based on held-out performance; investigate alignment and session/domain variability. Do not tune against evaluation participants.
4. Add successful-path and error-path API tests for upload, deletion, train, verify, fusion, and hierarchy; add camera/mic/browser checks.
5. Decide whether command recognition, export/comparison analytics, authentication, encrypted storage, and retention are in project scope before implementing them.
6. Update the stale README training/Python instructions and test command; this audit did not change existing project files other than adding this report.

## 15. One verification request, end to end

Example: a participant claims ID `111` and submits a face image.

```mermaid
sequenceDiagram
    actor Operator
    participant UI as React Verify page
    participant API as FastAPI main.py
    participant DB as SQLite / sample files
    participant FE as features.py
    participant VM as verification.py

    Operator->>UI: Select claimed ID, face, classifier; capture/upload file
    UI->>API: POST /api/verify/face (multipart form)
    API->>DB: Read references for claimed ID
    API->>FE: Extract probe face features
    loop Each enrolled reference
        API->>FE: Reopen and extract stored reference
        API->>VM: decide(modality, model, reference, probe)
        VM->>VM: pair vector → saved scaler/model → score ≥ threshold?
    end
    VM-->>API: Score, threshold, decision per reference
    API->>API: Select highest score
    API->>DB: Insert attempt result
    API-->>UI: JSON result, quality, explanation
    UI-->>Operator: Display API accept/reject and score
```

The specific code path is:

1. `App.tsx` captures the claimed user, modality, algorithm, and selected/captured file; Axios in `api.ts` sends the multipart request.
2. The route registered in `main.py` dispatches `/api/verify/{modality}` to `verify()`.
3. `verify()` looks up reference paths by claimed `user_id` and modality, enforces the upload size, and invokes `EXTRACTORS[modality]` for the probe and stored references.
4. For each reference, `verification.decide()` loads `data/models/{modality}_{algorithm}.joblib`, transforms the pair with the stored sklearn pipeline, and compares the higher-is-more-genuine score to the artifact threshold.
5. `verify()` selects the highest reference score, writes one attempt row, and returns JSON.
6. `App.tsx` displays the response. A preview animation by itself never becomes a positive decision.

For Pipeline, `hierarchical()` makes separate calls to the same `verify()` function in face→voice→optional-fingerprint order and combines their boolean decisions using AND policy.

## 16. Short explanation for a presentation

“VeriSense is a local research prototype for biometric verification, not person identification. It stores consented sample files and metadata locally, extracts handcrafted HOG/LBP face, MFCC/ZCR/RMS voice, or Gabor/LBP fingerprint features, creates same-person and different-person sample pairs, and trains an SVM or Random Forest. The current code uses participant-disjoint train, validation, and test groups; the validation group selects a threshold before test evaluation. It also has feature-level face/voice early fusion and a sequential face-then-voice policy with optional fingerprint. The UI can capture a webcam frame and microphone audio, but its face overlays and fingerprint animation are visual guides, not detectors or sensors. The current saved face SVM rejected every test pair and had AUC 0.50. Its old EER code overstated EER for tied scores; the corrected interpolation gives 50%, but no new real-data evaluation is possible yet because there are only four face participants. The project is therefore a prototype, not suitable for real access control.”

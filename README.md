<div align="center">
  <img src="assets/brand/verisense-banner.svg" alt="VeriSense — Multimodal Biometric Verification" width="100%" />
  <br />
  <p><strong>A modular biometric verification platform combining face, fingerprint, and speaker verification — with a research-only Face + Voice Early Fusion module.</strong></p>
  <p>
    <a href="https://github.com/mohamed-saied-1/VeriSense/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/mohamed-saied-1/VeriSense/ci.yml?branch=main&style=for-the-badge&label=CI"></a>
    <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white">
    <img alt="React" src="https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=111827">
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white">
    <img alt="Research" src="https://img.shields.io/badge/Research-Demo_Only-8B5CF6?style=for-the-badge">
  </p>
  <p>
    <a href="#overview">Overview</a> ·
    <a href="#modules">Modules</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#early-fusion">Early Fusion</a> ·
    <a href="#screenshots">Screenshots</a> ·
    <a href="#getting-started">Getting Started</a> ·
    <a href="#security-and-research-limitations">Limitations</a>
  </p>
</div>

---

## Overview

**VeriSense** is a modular biometric verification application built to explore multiple identity-verification signals through dedicated processing pipelines. Each modality has its own extraction and verification path, while the Early Fusion research module combines face and speaker features before a single classifier makes a verification decision.

The project brings together computer vision, image processing, speaker embeddings, classical machine learning, speech recognition, API engineering, and a React-based interface.

> **Research notice:** VeriSense is an academic/research project. The Early Fusion implementation is isolated from production application authorization and must not be treated as production-grade identity or access-control infrastructure.

## At a glance

| Area | Implementation |
|---|---|
| Face verification | `improved_v2` descriptor using HOG + uniform LBP |
| Fingerprint verification | Traditional Gabor/minutiae path and a separate DeepPrint research path |
| Speaker verification | Frozen ECAPA-TDNN embeddings with a dedicated verification classifier |
| Voice commands | Whisper speech-to-text path, separate from speaker authentication |
| Multimodal verification | One Face + ECAPA Voice Early Fusion RBF-SVM research model |
| Backend | Python, FastAPI, SQLite |
| Frontend | React, TypeScript/JavaScript, Vite |
| ML / CV | PyTorch, SpeechBrain, scikit-learn, OpenCV, NumPy, scikit-image |

## Modules

### 1. Face Verification

The existing `improved_v2` face descriptor combines two handcrafted feature families:

- **HOG — 8,100 values:** captures local gradient orientation and edge structure.
- **Uniform LBP — 10 values:** captures local texture patterns.
- **Combined descriptor — 8,110 values.**

The resulting representation is used by the standalone face-verification path. The Early Fusion research module reuses this extractor rather than training or replacing the existing face component.

### 2. Fingerprint Verification

VeriSense contains two separate fingerprint paths:

- **Traditional path:** image-processing operations, Gabor filtering, and minutiae extraction (ridge endings and bifurcations).
- **DeepPrint path:** a pretrained fixed-length representation with 256 texture values and 256 minutiae values (512 values total), followed by a separate pair-scoring classifier.

The DeepPrint and legacy paths remain separate from the Face + Voice Early Fusion module.

### 3. Speaker Verification

The speaker-verification path uses a frozen **ECAPA-TDNN** encoder from SpeechBrain (`speechbrain/spkrec-ecapa-voxceleb`). It extracts a 192-dimensional speaker embedding. A dedicated classifier and threshold are used by the existing voice-verification flow.

### 4. Voice Commands

Whisper is used for speech-to-text and command recognition. It is **not** the speaker-authentication model:

- ECAPA-TDNN estimates speaker identity similarity.
- Whisper transcribes spoken content.

Recognized text alone is not authorization. Existing command safeguards, permissions, and confirmation requirements remain separate.

### 5. Face + Voice Early Fusion

The research Early Fusion module combines pairwise Face and ECAPA Voice features into one vector and trains one RBF-SVM classifier. It has its own isolated model package, research enrollment storage, and additive API endpoints.

## Architecture

<img src="assets/brand/architecture.svg" alt="VeriSense high-level architecture" width="100%" />

The React/Vite frontend communicates with FastAPI through HTTP endpoints. The backend dispatches requests to independently scoped biometric services. Early Fusion uses a separate research path and does not replace the existing Face, Voice, Whisper, or Fingerprint flows.

### Early Fusion processing flow

<img src="assets/brand/early-fusion.svg" alt="Early Fusion feature extraction and classification flow" width="100%" />

## Early Fusion

### Dataset and protocol

The implementation uses a selected subset of **CREMA-D**, chosen because the dataset provides audiovisual clips linked to the same actor identity.

| Item | Reported run |
|---|---:|
| Selected actors | 32 |
| Original actor split | 22 train / 5 validation / 5 test |
| Exact-stem media pairs before quality filtering | 2,617 |
| Usable Face extractions | 2,616 |
| Usable ECAPA embeddings | 2,096 |
| Usable paired Face + Voice samples | 2,096 |

Samples are paired by exact filename stem and actor identity. The four-reference enrollment protocol uses four distinct paired samples; probes are separate from enrollment references. Actor-level splits prevent the same actor from appearing in more than one split.

### Fused representation

For each modality, the pair representation uses absolute difference, element-wise product, and cosine similarity.

| Feature block | Dimension |
|---|---:|
| Face pair features | 16,221 |
| ECAPA Voice pair features | 385 |
| **Concatenated Early Fusion vector** | **16,606** |

Independent `StandardScaler` instances are fitted on training pairs only. Their outputs are concatenated in Face-then-Voice order and passed to one RBF SVM (`C=1`, `gamma=scale`, balanced class weights). The operating threshold is selected on validation data and frozen before test evaluation.

### Reported evaluation for the initial run

| Split | Actors | Genuine / impostor trials | Accuracy | FAR | FRR | HTER | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 5 | 281 / 1,124 | 100% | 0% | 0% | 0% | 1.000 |
| Test (frozen threshold) | 5 | 331 / 1,324 | 100% | 0% | 0% | 0% | 1.000 |

**Interpretation matters:** the test set contains only five identities. The many genuine/impostor trials are repeated and correlated because they reuse a small number of actors, references, and probes. These results describe this saved pilot protocol only; they do not establish real-world error rates, demographic robustness, cross-device performance, liveness, or production reliability.

### Research API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/early-fusion/status` | Artifact and service readiness |
| `POST` | `/api/early-fusion/enroll` | Four paired Face + Voice references |
| `POST` | `/api/early-fusion/verify` | Separate Face and Voice probe verification |

All Early Fusion responses remain marked `research_mode: true` and `production_ready: false`. Research enrollment is isolated from the application participant database and does not grant application permissions.

## Screenshots

The following screenshots were supplied with the project and show the current interface and selected workflows.

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/01-dashboard-overview.png" alt="VeriSense dashboard" width="100%"><sub><b>Dashboard</b> — application overview</sub></td>
    <td width="50%"><img src="assets/screenshots/02-face-verification.png" alt="Face verification screen" width="100%"><sub><b>Face Verification</b> — verification interface</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/screenshots/03-face-feature-processing.png" alt="Face feature processing preview" width="100%"><sub><b>Face Processing</b> — preprocessing and feature visualization</sub></td>
    <td width="50%"><img src="assets/screenshots/04-voice-verification.png" alt="Voice verification screen" width="100%"><sub><b>Voice Verification</b> — speaker workflow</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/screenshots/05-voice-commands.png" alt="Voice command screen" width="100%"><sub><b>Voice Commands</b> — speech interaction workflow</sub></td>
    <td width="50%"><img src="assets/screenshots/06-system-pipeline.png" alt="VeriSense pipeline screen" width="100%"><sub><b>Pipeline</b> — biometric system workflow</sub></td>
  </tr>
</table>

> **Before publishing:** some supplied screenshots visibly contain face samples or biometric previews. Publish them only if you have permission to share the depicted person's image and the screenshot contains no private identifiers or sensitive session information. Replace or remove any screenshot that is not cleared for public release.

## Technology stack

- **Backend:** Python, FastAPI, Uvicorn, SQLite.
- **Frontend:** React, Vite, TypeScript/JavaScript.
- **Machine learning:** scikit-learn (SVM, scaling, evaluation).
- **Deep learning / speaker features:** PyTorch, SpeechBrain, ECAPA-TDNN.
- **Computer vision / image processing:** OpenCV, NumPy, scikit-image.
- **Speech recognition:** Whisper.
- **Developer tooling:** Git, Git LFS, Pytest, GitHub Actions, local Git hooks.

## Getting started

### Prerequisites

- Windows, macOS, or Linux.
- Python version compatible with the backend dependencies (the development environment used Python 3.13).
- Node.js and npm compatible with the frontend lockfile.
- Git. Git LFS is needed only if you intentionally manage large permitted binary assets through LFS.

### Backend

From the repository root, create and activate the project's Python environment, install the backend requirements documented in the repository, then run:

```powershell
python -m uvicorn app.main:app --app-dir backend --reload
```

The local API documentation is normally available at `http://127.0.0.1:8000/docs`.

Some research/model paths use dedicated environments and locally managed model artifacts. Follow the relevant module documentation; those environments and artifacts are not included in this public source package.

### Frontend

```powershell
Set-Location frontend
npm ci
npm run dev
```

Use the local URL printed by Vite in the terminal.

## Repository safety and development

This repository includes:

- GitHub Actions for lightweight repository checks and frontend build.
- Dependabot configuration for dependency and GitHub Actions update proposals.
- Issue and pull-request templates.
- Local pre-commit, commit-message, and pre-push hooks.
- A repository guard that blocks common secrets, private key material, local datasets, model weights, database files, and oversized staged files.

Install local hooks on Windows:

```powershell
.
scripts\dev\Install-GitHooks.ps1
```

Run the repository safety check manually:

```powershell
python scripts/dev/repo_guard.py --mode ci
```

The hooks are local checks, not a replacement for code review, CI, or secret scanning. Always inspect the GitHub Desktop **Changes** list before committing and publishing.

## Security and research limitations

- Never commit `.env` files, credentials, private keys, user recordings, raw biometric images, datasets, model weights, generated galleries, database files, or local virtual environments.
- CREMA-D media and pretrained checkpoints have their own terms. Those terms do not automatically become part of this repository's code license.
- The source repository does not currently declare a project-wide software license. Public visibility does not itself grant permission to reuse the code. Add a license only after choosing the intended terms.
- Early Fusion is research/demo functionality, not a production authentication factor. Its current five-identity test cohort is too small to establish operational security or generalization.
- Do not use this project to make consequential access decisions without independent security, privacy, consent, liveness, and biometric-performance reviews.

See [SECURITY.md](SECURITY.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Contributing

Issues and focused pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md), keep changes scoped, run the relevant tests, and never include private biometric data or model artifacts.

## Citation

If you use or discuss the research implementation, cite the repository and the underlying datasets/models independently. See [`CITATION.cff`](CITATION.cff) and the original CREMA-D / SpeechBrain / DeepPrint references for their own terms and publications.

---

<div align="center">
  <sub>VeriSense · Multimodal Biometric Verification · Academic / Research Project</sub>
</div>

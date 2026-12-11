# VeriSense Architecture

## Component boundaries

```mermaid
flowchart TB
    UI[React + Vite Frontend] -->|HTTP / JSON / multipart| API[FastAPI Application]
    API --> FACE[Face Verification\nHOG + LBP]
    API --> FP[Fingerprint Verification\nGabor / Minutiae / DeepPrint]
    API --> VOICE[Speaker Verification\nECAPA-TDNN + classifier]
    API --> ASR[Voice Commands\nWhisper speech-to-text]
    API --> EF[Early Fusion Research\nFace + ECAPA + one RBF SVM]
    API --> DB[(SQLite application storage)]
    EF --> RS[(Isolated research storage)]
    EF --> ART[Research model package]
```

## Early Fusion data flow

```mermaid
flowchart LR
    V[CREMA-D video] --> FD[Face crop + improved_v2]
    A[Paired CREMA-D WAV] --> EC[ECAPA-TDNN embedding]
    FD --> FT[Face descriptor]
    EC --> VT[Voice embedding]
    FT --> FP[Face pair features]
    VT --> VP[Voice pair features]
    FP --> FS[Face scaler]
    VP --> VS[Voice scaler]
    FS --> CAT[Concatenate]
    VS --> CAT
    CAT --> SVM[Single RBF SVM]
    SVM --> D[ACCEPT / REJECT]
```

## Trust boundaries

- The Face, Voice, Whisper, and Fingerprint modules are independently scoped.
- Early Fusion uses a research-only enrollment/session store and its own artifact package.
- Early Fusion output does not authorize application actions or replace production participant authentication.
- Raw biometric data and local model binaries must remain outside the public source repository.

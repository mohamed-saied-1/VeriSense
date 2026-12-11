# User guide

1. Start the FastAPI backend and Vite frontend using the README commands.
2. In Enrollment, create a pseudonymous participant and confirm consent.
3. Add at least two samples for each person and modality you intend to train. Keep face and voice samples that should form fusion examples in the same capture session. Training requires at least six participants per modality for disjoint training, validation, and test cohorts.
4. In Model lab, train SVM or Random Forest for a modality, including Face + Voice Fusion. Insufficient or unpaired data produces a clear API error. Successful runs save the evaluation report under `data/reports/`.
5. In Verify, select the claimed participant and modality, then upload a new capture. Early Fusion requires both a face image and voice recording.
6. Inspect the score, validation-selected threshold, quality information, and explanation. The score is a match score, not a calibrated identity confidence or probability. See `docs/EVALUATION_REPORT.md` for current evaluation status.
7. On Verify or Pipeline, allow local camera/microphone access to capture inputs, or use the upload controls. Browser alignment overlays do not detect a face and are not a liveness test.
8. Delete participant data from Enrollment when retention is no longer needed.

Dashboard totals, recent events, and the pair-score chart come from real local backend attempts. Empty results mean no relevant records exist. The camera and microphone panels use browser device data; the multi-factor trace shows stage results returned by the backend. Speech commands are not available.

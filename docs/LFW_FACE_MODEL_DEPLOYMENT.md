# LFW Combined SVM deployment record

**Activation date:** 2026-11-08
**Status:** Active for the VeriSense face verification endpoint
**Scope:** Deploy the original LFW `combined_svm` research candidate. No model was retrained.

## Active artifact

| Property | Deployed value |
|---|---|
| Model ID | `lfw_face_combined_svm` |
| Version | `1.0.0-lfw_resume_20261108T055847752536Z` |
| Experiment | `lfw_resume_20261108T055847752536Z` / `combined_svm` |
| Dataset | Labeled Faces in the Wild (`datasets/face/LFW/`) |
| Source artifact | `data/experiments/lfw_classical_adaptive/lfw_resume_20261108T055847752536Z/models/combined_svm.joblib` |
| Deployed copy | `data/models/deployments/lfw_face_combined_svm_lfw_resume_20261108T055847752536Z.joblib` |
| Source and deployment SHA-256 | `15ff214e1af03ee01558e08209ad74c3589e4df0c4ec3ddaa69fc1740e643863` |
| Feature profile | `improved_v2` |
| Descriptor | HOG 8,100 + uniform LBP 10 = 8,110 values |
| Pair descriptor | Absolute difference + elementwise product + cosine similarity = 16,221 values |
| Estimator | `StandardScaler` + RBF SVC (`C=1`, `gamma=scale`, balanced weights, no probability mode, seed 42) |
| Decision protocol | `gallery_mean_v1`, arithmetic mean of exactly three valid references |
| Validation threshold | `0.5091415136190468` |

The threshold is read from the artifact's saved validation result. The experimental quality-adaptive policy was not enabled. The face endpoint continues to use the single global threshold, the stored feature profile, and the existing gallery mean protocol.

## Saved benchmark results

The original LFW experiment reported validation AUC `0.8488`, FAR `17.44%`, FRR `29.17%`, and HTER `23.30%` at the selected threshold, from 168 genuine and 1,680 impostor claims. Its previously evaluated test cohort reported accuracy `86.20%`, AUC `0.8649`, FAR `12.02%`, FRR `31.55%`, and EER `22.02%`, also on 168 genuine and 1,680 impostor claims.

The LFW test identities and gallery assignments were already used in prior LFW comparisons. These are historical benchmark results, not a new independent test. Claims reuse probes and galleries, so trial counts exceed the independent participant count. LFW results do not establish real-camera performance, liveness, spoof resistance, or suitability for consequential access control.

## Compatibility and activation

The existing strict artifact validator accepted the source candidate before deployment. It confirmed the fitted pipeline is a StandardScaler followed by an RBF SVC, the scaler expects 16,221 pair values, the profile is `improved_v2`, the stored calibration is valid, and the artifact declares `gallery_mean_v1` with mean aggregation. No compatibility checks were weakened.

The candidate was copied to the versioned deployment path, reloaded and validated, and its copy hash matched the source. The registry catalog now marks `lfw_face_combined_svm` as Active and the existing ORL Combined SVM as Backup. The active pointer was atomically replaced and now contains:

```json
{
  "schema_version": 1,
  "active_face_model_id": "lfw_face_combined_svm",
  "previous_face_model_id": "orl_face_combined_svm_run_20261107T160315856420Z"
}
```

A fresh Python process loaded the active LFW artifact and exact saved threshold. An isolated API check returned HTTP 200 from the registry and LFW comparison endpoints, reporting LFW Active and ORL Backup. ORL is a gallery-compatible backup and can be restored with the Model Laboratory's **Roll back to ORL backup** action; rollback changes only the active pointer. Legacy flat model files are not used for this rollback.

The Model Laboratory now reads the saved LFW comparison and shows the active descriptor, dataset, run/version, threshold, validation/test metrics, deployment hash, and ORL backup state. It does not offer PCA-HOG or HOG-only artifacts for activation. The manual image client sends `capture_source=Upload Image`; the automatic camera client sends `capture_source=Live Camera`. The face verification API echoes this diagnostic field. It does not change model scoring or the backend-owned decision.

## Isolated API integration smoke

The smoke script [`scripts/smoke_lfw_deployment.py`](../scripts/smoke_lfw_deployment.py) copies both models into a temporary data tree and uses a temporary SQLite database and sample directory. It uses actual LFW files; it does not write to the production database or retain smoke images after the temporary directory is removed.

- Four-image enrollment completed for two temporary participants. Each request used three separate reference files and one consistency probe; accepted enrollments stored the three references and excluded the probe from later galleries. No model or scaler was fit.
- Manual-upload-shaped verification requests returned the backend decision, active model ID/version, capture source, three per-reference scores, mean, and threshold.
- One genuine request was **ACCEPTED** at mean `0.606864568478717`; a different genuine request was **REJECTED** at mean `0.5091415136189928`, just below threshold `0.5091415136190468`. This boundary rejection is retained as observed behavior.
- A different-identity image claiming the first temporary participant was **REJECTED** at mean `0.33319290430673226`.
- The Live Camera multipart/API contract returned HTTP 200 and `capture_source=Live Camera` when supplied an actual LFW image. This checks the backend request path only; it is not a webcam capture test.
- A separate fresh-process active-loader check confirmed the versioned artifact is selected after process restart.

These are wiring smoke checks on benchmark images, not new accuracy measurements. No physical webcam session was performed as part of deployment.

## Preservation hashes

| File | Before deployment | After activation |
|---|---|---|
| `data/verisense.sqlite3` | `ba477a00f5ec22bdcc226d3fad12bda61a297856773a528b62aada52fb1ab8fb` | same |
| Existing ORL deployment artifact | `fdc420cbd48f8d8881fd028947546b90c198547476c45d86acb7a055a9ab25a2` | same |
| Original LFW research artifact | `15ff214e1af03ee01558e08209ad74c3589e4df0c4ec3ddaa69fc1740e643863` | same |
| LFW versioned deployment copy | absent | `15ff214e1af03ee01558e08209ad74c3589e4df0c4ec3ddaa69fc1740e643863` |
| Active pointer | `9d6bec67a307281ac65a99c9895794d747c7c73e30ab03045772a0b99f82acd8` | `7f63c824ab1eab29600dd5a1bb2f5ee1059c23fa071ec96c4391090082d159c4` |
| Registry catalog | `6548d4533bf9b8b0ca5206c5fa29897a7ee73fd38158bcc017af9356381def52` | `c0912f52e4097792c06d84563e2421800af262c6781a1a1cb1661ee863e1401d` |

The intentional production changes were the versioned deployment copy, registry catalog update, and active pointer update. The database, existing ORL artifact, and LFW source artifact are unchanged. No enrollment records were added to production.

## Tests

- Backend suite: **70 passed** with `python -m pytest -q --basetemp=.pytest-lfw-deploy-tmp tests` from `backend`.
- Focused registry tests validate the LFW schema/hash, isolated registration and activation, strict threshold loading, ORL Backup preservation, and compatible rollback.
- Actual-LFW API smoke: temporary four-image enrollment, manual verification request, automatic-camera request contract, genuine/impostor claims, and reload passed.
- Frontend: `npm run build` passed (`tsc -b` and Vite production build).
- No production model training, threshold selection, or activation of another candidate occurred.

## Limitations

The LFW model's measured FAR and FRR remain material, the benchmark test identities were already exposed to earlier comparison work, and its web-collected portraits do not represent a consented camera study. The deployment makes the saved candidate the active implementation; it does not establish biometric security or real-world reliability. Collect a separate, consented, participant-disjoint camera cohort before making those claims.

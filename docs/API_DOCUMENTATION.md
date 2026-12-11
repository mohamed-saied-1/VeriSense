# API notes

Interactive OpenAPI documentation: `/docs`.

- `GET /api/health`, `GET /api/dashboard`, `GET /api/users`, `GET /api/models`
- `POST /api/users` JSON `{user_id, display_name, consent:true}`; `DELETE /api/users/{user_id}`
- `POST /api/samples/{face|voice|fingerprint}` multipart `user_id`, optional `session_id`, `file`
- `POST /api/train/{modality}?algorithm=svm|random_forest`
- `POST /api/verify/{modality}` multipart `user_id`, `algorithm`, `file`, optional `model_id`
- `POST /api/verify/fusion` multipart `user_id`, `algorithm`, `face_file`, `voice_file`, optional `model_id`; train it at `/api/train/fusion`
- `POST /api/verify/hierarchical` multipart `user_id`, `face`, `voice`, optional classifier names, and optional `fingerprint_required=true` plus `fingerprint`

Fusion training and verification pair face and voice samples only when both the participant ID and capture session ID match. Upload the face and voice samples during the same enrollment session.

Newly trained candidates use the `gallery_mean_v1` decision protocol. Pair classifiers are fitted on training participants. Validation and test use probe-to-gallery trials, exclude each genuine probe by sample ID, score every claimed-identity reference, and take the arithmetic mean. HTER threshold calibration is performed on validation gallery trials; a calibration-invalid candidate has no threshold and is not scored against the test cohort. Artifacts and report sidecars have unique experiment IDs and do not overwrite existing models.

Verification returns the protocol and aggregation method, reference IDs, individual reference scores, valid reference count, aggregate mean, threshold, decision, and exact-file duplicate/replay indicator. The replay indicator is a byte-duplicate warning, not proof of liveness or physical identity. `GET /api/models` lists legacy, candidate, and degenerate artifact statuses. An old artifact without `decision_protocol: gallery_mean_v1` returns HTTP 409 from the new verification routes rather than being treated as gallery calibrated. A gallery model can be selected with `model_id`; otherwise the newest calibration-valid gallery artifact for the requested modality/algorithm is used.

Invalid media/quality returns 422; missing participant 404; duplicate participant 409; oversize upload 413; missing or incompatible model returns 409. Training requires at least six participants with two valid samples each for disjoint train, validation, and test cohorts. Pair counts and gallery-trial counts are dependent observations, not independent participant counts. Verification scores increase with genuine-match evidence; neither SVM score transforms nor Random Forest probabilities are assumed calibrated identity probabilities. Responses contain scores, thresholds, decisions, and quality summaries, never raw file contents or local storage paths. See `GALLERY_VERIFICATION_PROTOCOL.md` for the full protocol and limitations.

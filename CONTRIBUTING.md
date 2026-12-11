# Contributing to VeriSense

Thank you for helping improve VeriSense. Keep contributions focused and preserve the boundaries between existing biometric modules.

## Before opening a pull request

1. Open an issue for substantial changes or architectural proposals.
2. Keep changes scoped to one module whenever possible.
3. Do not change existing model weights, preprocessing, thresholds, enrollment, or authorization behavior without an explicitly reviewed design.
4. Never commit private biometric data, datasets, recordings, model weights, secrets, databases, or local environments.
5. Add or update tests for changed behavior.
6. Run the relevant backend tests and the frontend production build.
7. Update documentation when API behavior, setup, or model assumptions change.

## Commit messages

Use concise Conventional Commit-style messages:

- `feat: add a scoped capability`
- `fix: handle an invalid upload`
- `docs: clarify research limitations`
- `test: cover feature validation`
- `chore: update development tooling`

## Pull requests

Include the purpose, scope, tests run, screenshots for UI changes, and any data/model implications. Explicitly disclose tests that were skipped, stalled, or not run.

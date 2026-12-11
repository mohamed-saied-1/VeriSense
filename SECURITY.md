# Security Policy

## Scope

VeriSense is an academic/research project. The Early Fusion module is explicitly research-only and is not a production authentication or access-control system.

## Reporting a vulnerability

Please do not publish credentials, private biometric samples, or exploit details in a public issue. Contact the repository owner through the private contact method listed on the GitHub profile and include:

- A concise description of the issue.
- Reproduction steps using synthetic or non-sensitive data.
- The affected module and version/commit.
- The potential impact.

Do not attach real face images, voice recordings, fingerprint images, database files, API tokens, or private model artifacts.

## Data handling

- Never commit `.env` files, credentials, private keys, database files, user captures, biometric galleries, datasets, model checkpoints, or generated embedding caches.
- Treat face, voice, and fingerprint samples as sensitive personal data.
- Obtain documented consent and follow the dataset/model terms before processing or redistributing data.
- Research predictions must not be used as production authorization decisions.

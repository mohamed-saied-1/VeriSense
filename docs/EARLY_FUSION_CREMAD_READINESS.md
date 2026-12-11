# CREMA-D dataset preparation and pairing readiness

**Status: blocked before metadata acquisition.** This is an inventory and
acquisition-preparation task only. No media, LFS objects, production records,
models, thresholds, routes, or frontend components were changed.

## Preservation and local state

The CREMA-D destination `data/external/CREMA-D/` is absent. Neither `git` nor
`git-lfs` is available on PATH in the current PowerShell environment, so an
official metadata clone and pointer inventory could not be performed. The
requested output files were created with an explicit blocked status; unknown
local counts and byte totals are `null`, not zero or estimated from unrelated
repository totals. No media download was attempted.

The repository `.gitignore` already contains `/data/`, which ignores the
dataset destination and experiment outputs. No `.gitignore` edit was needed.
The acquisition tool's default mode only audits a local tree. Metadata cloning
requires `--clone-metadata`; LFS media transfer separately requires
`--download` and a byte-budget check (default maximum 5,000,000,000 bytes).

## Official dataset and terms

The [official CREMA-D repository](https://github.com/CheyneyComputerScience/CREMA-D)
documents 91 actors and 7,442 original clips. Its README describes
`VideoDemographics.csv` as the Actor ID mapping and says the Actor ID is the
first four digits of the media filename. Filename-stem pairing in this
preparation tool is exact; demographics, emotions, gender, and file order are
not used to infer identity. The repository documents
[Git LFS media](https://github.com/CheyneyComputerScience/CREMA-D/blob/master/.gitattributes)
and the [GitLab mirror](https://gitlab.com/cs-cooper-lab/crema-d-mirror) as a
fallback when GitHub access fails.

The README describes the repository as approximately 7.55 GB overall. That
figure includes data outside this task's requested `VideoFlash/` and
`AudioWAV/` scope and is **not** used as their download estimate. Per-file LFS
sizes must come from the local pointer files. The README also instructs users
to complete its CREMA-D usage form. It identifies the repository code/data
terms as LGPL-3.0 for code, ODbL 1.0 for the database, and DBCL 1.0 for its
contents; confirm those terms and any form/access requirements for the
intended research use before fetching media.

The README flags problematic video files that require a later real-media
quality review: `1076_MTI_NEU_XX.flv` (very short/no audio),
`1076_MTI_SAD_XX.flv` (error picture/no audio/very short),
`1064_TIE_SAD_XX.flv` (no duration), and `1064_IEO_DIS_MD.flv` (long clip with
multiple emotion displays). It also documents that some earlier VideoFlash
files lacked audio and that updated versions were made by merging WAV audio.
Those observations do not imply any other file decodes or has a detectable
face, usable speech, or successful ECAPA processing. AudioMP3 is out of scope.

## Inventory and split outputs

The generated files are under
`data/experiments/early_fusion_cremad_preparation/`:

- `inventory.json`: currently `BLOCKED_METADATA_MISSING`; reports that the
  destination, Git, and Git LFS are unavailable. Dataset totals are `null`.
- `paired_manifest.csv`: header-only until exact local stems and LFS pointers
  can be read.
- `split_manifest.json`: blocked with no assignments. The tool will assign
  every demographic Actor ID deterministically with seed `20261119` once the
  metadata exists. It uses identity-level 70/15/15 train/validation/test
  partitions; actors with fewer than five matched stems remain listed and are
  marked ineligible rather than silently dropped.
- `download_plan.json`: full eligible and maximum-cardinality budgeted-subset
  byte totals are `null` because no LFS pointers are available. The subset
  algorithm requires at least one identity from each preassigned split and
  uses only `VideoFlash`/`AudioWAV` bytes.

Five exact matched stems per actor is the minimum eligibility count: four
distinct references plus at least one separate probe. LFS pointer sizes are
metadata estimates only. They do not attest to file validity or successful
decoding.

## Tool behavior and tests

`backend/scripts/audit_cremad_pairing.py` supports shallow pointer-only clone
from GitHub, falling back to the documented GitLab mirror, with
`GIT_LFS_SKIP_SMUDGE=1`. It parses LFS SHA-256 object IDs and byte sizes,
counts exact stem matches/missing counterparts per actor, and creates an
identity-disjoint split proposal. The separate `--download` option fetches
only selected actors' `VideoFlash` and `AudioWAV` LFS patterns, is resumable
through Git LFS's object cache, and refuses a subset above `--max-gb`.
Media transfer is never initiated by default.

Focused fixture tests: **7 passed**. Fixtures use temporary files and
synthetic LFS pointer text solely to test parsing, exact matching, actor
validation, missing counterparts, size accounting, deterministic identity
splitting, budget subset selection, and no-download default behavior. They
are not dataset observations or biometric results. No full backend suite or
frontend build was run because this task changes only an inventory utility
and its isolated tests.

## Next steps

Install Git for Windows and Git LFS, reopen PowerShell, then run from the
repository root:

```powershell
python backend/scripts/audit_cremad_pairing.py --clone-metadata
```

This shallow clone skips LFS smudging and does not fetch media. Review the
generated exact per-actor inventory and `download_plan.json`. Only if the
budgeted subset and usage terms are acceptable, explicitly fetch it with:

```powershell
python backend/scripts/audit_cremad_pairing.py --download --max-gb 5
```

The command calculates the deterministic subset from the cloned pointer
metadata and enforces the 5 GB cap before calling Git LFS. It does not train a
model or validate media quality. A separate post-download audit will still be
needed for video/audio decoding, face visibility, speech duration, and feature
extraction readiness.

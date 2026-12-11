# Vendored DeepPrint source

The files under `flx/models/` are copied from the official repository
[`tim-rohwedder/fixed-length-fingerprint-extractors`](https://github.com/tim-rohwedder/fixed-length-fingerprint-extractors)
at commit `7accfca1f33b9b42bfd220e43cd5bc13b4a7fa13` (2024-01-26).
The source is distributed under LGPL-3.0; the complete license is in
`LICENSE`. `InceptionV4.py` retains its upstream BSD-3-Clause header. The only
local source adjustment moves the `torchvision` import inside
`LocalizationNetwork.__init__`; this keeps module import compatible with the
selected `DeepPrint_TexMinu` variant, which does not instantiate localization,
and preserves behavior for localization variants when torchvision is present.
The selected architecture, tensor operations, and weights are unchanged. A
separate `DeepPrint_TexMinu_512` weight file is downloaded from the
repository-linked Google Drive folder; that checkpoint's own license/usage
terms are not stated in the folder.

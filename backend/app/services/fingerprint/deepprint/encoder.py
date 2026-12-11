"""Frozen inference adapter for the official DeepPrint_TexMinu_512 weights."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

OFFICIAL_SOURCE_COMMIT = "7accfca1f33b9b42bfd220e43cd5bc13b4a7fa13"
INPUT_SIZE = 299
TEXTURE_DIM = 256
MINUTIA_DIM = 256
EMBEDDING_DIM = TEXTURE_DIM + MINUTIA_DIM
NUM_TRAINING_FINGERPRINTS = 8000
PREPROCESSING_VERSION = "official_pad_resize_gray01_299_v1"
VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[4] / "ml_artifacts" / "VeriSense_Fingerprint" / "pretrained" / "best_model.pyt"


class DeepPrintInputError(ValueError):
    pass


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def preprocess_image_bytes(raw: bytes):
    """Apply the official grayscale, float-[0,1], centered pad, 299 resize path.

    The selected TexMinu variant has no localization network. It uses the
    repository's generic `pad_and_resize_to_deepprint_input_size` behavior:
    center-pad to square with 0.0, then antialiased bilinear resize using the
    same PyTorch tensor operation used by torchvision's transform.
    """
    try:
        import torch
        import torch.nn.functional as torch_functional
    except Exception as exc:  # pragma: no cover - depends on isolated runtime
        raise RuntimeError("DeepPrint runtime requires the configured PyTorch package.") from exc
    if not raw:
        raise DeepPrintInputError("Fingerprint image is empty.")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2 or min(image.shape) < 64:
        raise DeepPrintInputError("Fingerprint image is unreadable or too small.")
    if int(image.max()) - int(image.min()) < 5:
        raise DeepPrintInputError("Fingerprint image has insufficient contrast.")
    # Match torchvision's ToTensor for uint8 grayscale input: CHW float32 in
    # [0, 1]. The tensor padding and resize below use the same torch operations
    # used by torchvision's tensor backend, so torchvision is not a runtime
    # dependency of the application.
    tensor = torch.from_numpy(image.copy()).unsqueeze(0).to(dtype=torch.float32).div_(255.0)
    height, width = tensor.shape[-2:]
    pad_width = 0 if width >= height else int((height - width) / 2)
    pad_height = 0 if height >= width else int((width - height) / 2)
    # torchvision's tensor pad argument is ordered left/top/right/bottom,
    # while torch.nn.functional.pad uses left/right/top/bottom. Translate the
    # tuple so the old torchvision preprocessing yields identical pixels.
    tensor = torch_functional.pad(
        tensor, (pad_width, pad_width, pad_height, pad_height), value=0.0
    )
    tensor = torch_functional.interpolate(
        tensor.unsqueeze(0), size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear",
        align_corners=False, antialias=True,
    ).squeeze(0)
    if tensor.shape != (1, INPUT_SIZE, INPUT_SIZE) or not bool(torch.isfinite(tensor).all()):
        raise DeepPrintInputError("Preprocessed fingerprint does not match the finite 1x299x299 input contract.")
    return tensor


class FrozenDeepPrintEncoder:
    """Load the official architecture/checkpoint and expose one finite 512-D vector."""

    def __init__(self, checkpoint: Path | None = None):
        import torch

        source = str(VENDOR_ROOT)
        if source not in sys.path:
            sys.path.insert(0, source)
        from flx.models.deep_print_arch import DeepPrint_TexMinu

        self.torch = torch
        self.checkpoint = Path(checkpoint or DEFAULT_CHECKPOINT).resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Official DeepPrint checkpoint is missing: {self.checkpoint}")
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = payload.get("model_state_dict") if isinstance(payload, dict) else None
        if not isinstance(state, dict):
            raise ValueError("Official checkpoint does not contain model_state_dict.")
        self.model = DeepPrint_TexMinu(
            num_fingerprints=NUM_TRAINING_FINGERPRINTS,
            texture_embedding_dims=TEXTURE_DIM,
            minutia_embedding_dims=MINUTIA_DIM,
        )
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if self.model.training or any(parameter.requires_grad for parameter in self.model.parameters()):
            raise RuntimeError("DeepPrint weights must remain frozen in evaluation mode.")

    def encode_tensor(self, image_tensor) -> np.ndarray:
        torch = self.torch
        if tuple(image_tensor.shape) != (1, INPUT_SIZE, INPUT_SIZE):
            raise DeepPrintInputError("Expected one preprocessed 1x299x299 fingerprint tensor.")
        # Upstream DeepPrint_TexMinu uses squeeze() in its texture branch, which
        # removes the batch axis for batch size 1. Duplicate the inference input
        # in eval mode, then keep one result; BatchNorm is in eval and no grads run.
        batch = image_tensor.unsqueeze(0).repeat(2, 1, 1, 1)
        with torch.inference_mode():
            output = self.model(batch)
        texture = output.texture_embeddings[0]
        minutiae = output.minutia_embeddings[0]
        vector = torch.cat((texture, minutiae), dim=0).detach().cpu().numpy().astype(np.float32, copy=False)
        if vector.shape != (EMBEDDING_DIM,) or not np.isfinite(vector).all():
            raise ValueError("DeepPrint produced an invalid embedding dimension or non-finite values.")
        return vector

    def encode_bytes(self, raw: bytes) -> np.ndarray:
        return self.encode_tensor(preprocess_image_bytes(raw))

"""Asset kinds: an open, namespaced vocabulary (DESIGN 3.12 + roadmap
"templates/asset distribution").

A kind says what an asset *is for* - the axis pickers filter on and
substitution UX groups by - without repeating ComfyUI's folder taxonomy
(where "kind" was literally which directory a file sat in, so a new model
family meant patching folder_paths). Kinds are plain namespaced strings,
``namespace/name`` with optional deeper segments: ``media/image``,
``model/lora``, ``model/diffusion``. The vocabulary is OPEN - packs and
templates may mint kinds freely - while the grammar is closed, so kinds
sort, compare, and prefix-filter mechanically forever.

Kind is presentation/index metadata, never execution identity: it joins
widgets, needs, and catalogs, and it never joins schema signatures or
cache keys.
"""

from __future__ import annotations

import re
from pathlib import Path

from .identity import AssetError

_KIND_RE = re.compile(r"^[a-z0-9][a-z0-9-]*(/[a-z0-9][a-z0-9-]*)+$")

# Conventional core kinds. A convention, not an enum: validation accepts
# any grammatical kind, and unknown kinds are first-class everywhere.
KIND_MEDIA_IMAGE = "media/image"
KIND_MEDIA_VIDEO = "media/video"
KIND_MEDIA_AUDIO = "media/audio"
KIND_MEDIA_MODEL3D = "media/model3d"
KIND_MODEL_CHECKPOINT = "model/checkpoint"
KIND_MODEL_DIFFUSION = "model/diffusion"
KIND_MODEL_LORA = "model/lora"
KIND_MODEL_VAE = "model/vae"
KIND_MODEL_TEXT_ENCODER = "model/text-encoder"
KIND_MODEL_EMBEDDING = "model/embedding"

MODEL_EXTENSIONS = frozenset(
    {".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft", ".gguf", ".onnx"}
)


def canonical_asset_kind(kind: str) -> str:
    return "model/upscaler" if kind == "model/upscale" else kind


def file_asset_kind(name: str, media_type: str, mount_kind: str) -> str:
    if (
        mount_kind == KIND_MEDIA_VIDEO
        and media_type == "application/octet-stream"
        and Path(name).suffix.lower() in {".ts", ".mts", ".m2ts"}
    ):
        return ""
    if mount_kind and (
        not mount_kind.startswith("model/") or Path(name).suffix.lower() in MODEL_EXTENSIONS
    ):
        return canonical_asset_kind(mount_kind)
    major = media_type.partition("/")[0]
    return f"media/{major}" if major in {"audio", "image", "video"} else ""


def is_asset_kind(text: str) -> bool:
    return _KIND_RE.match(text) is not None


def require_asset_kind(text: str) -> str:
    """Validate a kind string: lowercase alphanumeric/hyphen segments,
    '/'-separated, at least two segments (a bare word is not namespaced)."""
    if not is_asset_kind(text):
        raise AssetError(
            "not a valid asset kind (expected 'namespace/name' with "
            f"lowercase [a-z0-9-] segments): {text!r}"
        )
    return text

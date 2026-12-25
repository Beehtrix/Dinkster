"""Model location folder declarations shared by grants and removal safety."""

from __future__ import annotations

import os
import re
import stat
import time
from pathlib import Path

from .client import LibraryError

MODEL_FOLDERS = {
    "model/checkpoint": "checkpoints",
    "model/lora": "loras",
    "model/vae": "vae",
    "model/text-encoder": "text_encoders",
    "model/diffusion": "diffusion_models",
    "model/controlnet": "controlnet",
    "model/upscaler": "upscale_models",
    "model/embedding": "embeddings",
    "model/clip-vision": "clip_vision",
    "model/audio-encoder": "audio_encoders",
    "model/background-removal": "background_removal",
    "model/config": "configs",
    "model/detection": "detection",
    "model/diffusers": "diffusers",
    "model/frame-interpolation": "frame_interpolation",
    "model/geometry-estimation": "geometry_estimation",
    "model/gligen": "gligen",
    "model/latent-upscaler": "latent_upscale_models",
    "model/optical-flow": "optical_flow",
    "model/patch": "model_patches",
    "model/style": "style_models",
    "model/hypernetwork": "hypernetworks",
    "model/photomaker": "photomaker",
}

MODEL_FOLDER_ALIASES = {
    "clip": "model/text-encoder",
    "unet": "model/diffusion",
}


def model_mounts(
    identifier: str, path: Path, kind: str, *, include_absent: bool = False
) -> tuple[tuple[str, Path, str, int], ...]:
    if kind:
        kind = "model/upscaler" if kind == "model/upscale" else kind
        return ((f"{identifier}-{kind.split('/')[1]}", path, kind, 0),)
    # Unrecognized directories declare open-vocabulary kinds alongside the conventional layout.
    folders = dict(MODEL_FOLDERS)
    present: set[str] | None = None
    deadline = time.monotonic() + 1.0
    children: list[Path] = []
    try:
        with os.scandir(path) as entries:
            for index, entry in enumerate(entries):
                if index >= 4096 or time.monotonic() >= deadline:
                    raise LibraryError("invalid", "model folder read limit exceeded; retry")
                children.append(path / entry.name)
    except OSError:
        # Failed root reads still declare grants so scanning exposes the failure.
        children = []
    else:
        if not include_absent:
            present = set()
    known = {*folders.values(), *MODEL_FOLDER_ALIASES}
    for child in sorted(children):
        if time.monotonic() >= deadline:
            raise LibraryError("invalid", "model folder read limit exceeded; retry")
        try:
            if not stat.S_ISDIR(child.stat().st_mode):
                continue
        except OSError:
            # Keep unreadable children so scanning can report their failure.
            pass
        if present is not None:
            present.add(child.name)
        kind = f"model/{child.name.replace('_', '-')}"
        if child.name not in known and re.match(r"^[a-z0-9][a-z0-9-]*$", kind[6:]):
            folders.setdefault(kind, child.name)
    if time.monotonic() >= deadline:
        raise LibraryError("invalid", "model folder read limit exceeded; retry")
    return tuple(
        (f"{identifier}-{suffix}", path / folder, kind, priority)
        for suffix, folder, kind, priority in (
            *((kind.split("/")[1], folder, kind, 0) for kind, folder in folders.items()),
            *((folder, folder, kind, 1) for folder, kind in MODEL_FOLDER_ALIASES.items()),
        )
        if present is None or folder in present
    )

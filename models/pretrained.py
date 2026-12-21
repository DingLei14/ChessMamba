"""Spatial-Mamba pretrained checkpoint locations. Safe to import without CUDA kernels."""

from __future__ import annotations

import os
from pathlib import Path

_SPATIAL_ROOT = Path(__file__).resolve().parent / "spatial_mamba"
DEFAULT_PRETRAINED = (
    _SPATIAL_ROOT / "pretrained" / "upernet_spatialmamba_4xb4-160k_ade20k-512x512_tiny_iter_144000.pth"
)
PRETRAINED_URL = (
    "https://github.com/DingLei14/ChessMamba/releases/download/v1.0/"
    "upernet_spatialmamba_4xb4-160k_ade20k-512x512_tiny_iter_144000.pth"
)
PRETRAINED_PAGE = "https://github.com/DingLei14/ChessMamba/releases/tag/v1.0"
PRETRAINED_MIRROR = "https://drive.google.com/file/d/1ngRweMh6vLjfZ43fb_o_ZyHs6psxb6Ix/view?usp=drive_link"


def resolve_pretrained_path(pretrained_path: str | None = None) -> str | None:
    possible_paths = []
    if pretrained_path:
        possible_paths.append(pretrained_path)
    possible_paths.extend(
        [
            str(DEFAULT_PRETRAINED),
            os.path.join(os.getcwd(), "models/spatial_mamba/pretrained", DEFAULT_PRETRAINED.name),
        ]
    )
    return next((p for p in possible_paths if p and os.path.exists(p)), None)

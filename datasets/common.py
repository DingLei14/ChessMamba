import os
from typing import Iterable

import albumentations as A
import numpy as np
from PIL import Image
from skimage import io


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def list_images(directory: str) -> list[str]:
    names = [n for n in os.listdir(directory) if n.lower().endswith(IMAGE_EXTS)]
    names.sort()
    return names


def read_image(path: str) -> np.ndarray:
    img = io.imread(path)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] > 3:
        return img[:, :, :3]
    return img


def image_size(path: str) -> tuple[int, int]:
    with Image.open(path) as img:
        w, h = img.size
    return h, w


def ensure_hwc3(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.ndim == 3 and img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    return img


def to_index_mask(label: np.ndarray) -> np.ndarray:
    if label.ndim == 3:
        return label[:, :, 0]
    return label


def color_to_index(color_label: np.ndarray, palette: np.ndarray) -> np.ndarray:
    if color_label.ndim == 2:
        return color_label.astype(np.int64)
    index_map = np.zeros(color_label.shape[:2], dtype=np.int64)
    for idx, color in enumerate(palette):
        mask = np.all(color_label[:, :, :3] == color, axis=-1)
        index_map[mask] = idx
    return index_map


def sliding_positions(total: int, window: int) -> list[int]:
    if total <= window:
        return [0]
    num = int(np.ceil(total / window))
    if num <= 1:
        return [0]
    step = (total - window) / (num - 1)
    positions = [int(round(i * step)) for i in range(num)]
    positions[-1] = max(0, total - window)
    return positions


def build_patch_index(num_images: int, image_hw, crop_size: int) -> list[tuple[int, int, int, int, int]]:
    """Build sliding-window evaluation indices as (image_idx, y, x, h, w)."""
    patch_index = []
    for idx in range(num_images):
        h, w = image_hw(idx)
        height, width = max(h, crop_size), max(w, crop_size)
        for y in sliding_positions(height, crop_size):
            for x in sliding_positions(width, crop_size):
                patch_index.append((idx, y, x, h, w))
    return patch_index


def pad_to_window(img: np.ndarray, crop_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    H, W = max(h, crop_size), max(w, crop_size)
    if img.ndim == 2:
        out = np.zeros((H, W), dtype=img.dtype)
        out[:h, :w] = img
        return out
    out = np.zeros((H, W, img.shape[2]), dtype=img.dtype)
    out[:h, :w] = img
    return out


def pad_if_needed(crop_size: int):
    kwargs = dict(min_height=crop_size, min_width=crop_size, border_mode=0)
    try:
        return A.PadIfNeeded(**kwargs, fill=0, fill_mask=0)
    except TypeError:
        return A.PadIfNeeded(**kwargs, value=0, mask_value=0)


def train_augment(crop_size: int, extra_targets=None):
    additional_targets = {"image2": "image"}
    if extra_targets:
        additional_targets.update(extra_targets)
    return A.Compose(
        [
            pad_if_needed(crop_size),
            A.RandomCrop(height=crop_size, width=crop_size),
            A.SquareSymmetry(p=1.0),
        ],
        additional_targets=additional_targets,
    )


def second_spatial_augment(crop_size: int, extra_targets=None):
    """Paired spatial transforms used by the original SECOND loader."""
    additional_targets = {"image2": "image"}
    if extra_targets:
        additional_targets.update(extra_targets)
    return A.Compose(
        [A.SquareSymmetry(p=1.0)],
        additional_targets=additional_targets,
    )


def second_spectral_augment():
    """Independent per-image color jitter used by the original SECOND loader."""
    return A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1, p=0.25)


def second_legacy_augment(crop_size: int, extra_targets=None):
    """Joint SECOND transforms used by the earlier 64.20 local recipe."""
    additional_targets = {"image2": "image"}
    if extra_targets:
        additional_targets.update(extra_targets)
    return A.Compose(
        [
            pad_if_needed(crop_size),
            A.RandomCrop(height=crop_size, width=crop_size),
            A.VerticalFlip(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.Transpose(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                scale_limit=0.5, rotate_limit=0, shift_limit=0.1, p=0.5, border_mode=0
            ),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1, p=0.5),
        ],
        p=0.8,
        additional_targets=additional_targets,
    )


def normalize_tensor(img: np.ndarray, mean: Iterable[float], std: Iterable[float]):
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    img = img.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0 if mean.max() <= 1.5 else img
    out = (img - mean) / std
    return np.transpose(out.astype(np.float32), (2, 0, 1))

import os
from pathlib import Path

import numpy as np
import yaml
from torch.utils.data import Dataset

from .common import (
    color_to_index,
    ensure_hwc3,
    list_images,
    normalize_tensor,
    read_image,
    second_legacy_augment,
    second_spatial_augment,
    second_spectral_augment,
)


SECOND_PALETTE = np.array(
    [
        [255, 255, 255],  # unchanged
        [0, 0, 255],      # water
        [128, 128, 128],  # ground
        [0, 128, 0],      # low vegetation
        [0, 255, 0],      # tree
        [128, 0, 0],      # building
        [255, 0, 0],      # playground
    ],
    dtype=np.uint8,
)

PAIR_SUBDIRS = ("im1", "im2", "label1", "label2")
DEFAULT_SPLIT_FILE = Path(__file__).with_name("second_split.yaml")


def load_second_split(path=None):
    split_path = Path(path) if path else DEFAULT_SPLIT_FILE
    if not split_path.is_file():
        raise FileNotFoundError(f"SECOND split file not found: {split_path}")
    with open(split_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    splits = {}
    for key in ("train", "val"):
        names = [Path(str(name).replace("\\", "/")).name for name in data.get(key, [])]
        if not names:
            raise ValueError(f"SECOND split file '{split_path}' is missing a non-empty '{key}' list")
        splits[key] = names
    overlap = set(splits["train"]) & set(splits["val"])
    if overlap:
        raise ValueError(f"SECOND train/val lists overlap on {len(overlap)} names")
    return splits


def _pair_roots(root, split):
    root = os.fspath(root)
    if split == "test":
        candidates = ("test", "Test")
    else:
        candidates = ("train_pool", "train", "Train", "val", "Val")
    found = []
    for name in candidates:
        pair_root = os.path.join(root, name)
        if os.path.isdir(os.path.join(pair_root, "im1")):
            found.append(pair_root)
    return found


def _locate_pair(pair_roots, name):
    for pair_root in pair_roots:
        paths = {sub: os.path.join(pair_root, sub, name) for sub in PAIR_SUBDIRS}
        if all(os.path.exists(path) for path in paths.values()):
            return paths
    return None


class SECOND(Dataset):
    """SECOND semantic change detection.

    Default layout:
        root/train|train_pool/{im1,im2,label1,label2}
        root/test/{im1,im2,label1,label2}

    Train/val membership is read from datasets/second_split.yaml.
    Pre-split train/val folders are also accepted.
    """

    SECOND_MEAN = np.array([0.4401, 0.4473, 0.4600], dtype=np.float32)
    SECOND_STD = np.array([0.1915, 0.1829, 0.1884], dtype=np.float32)
    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    MEAN = IMAGENET_MEAN
    STD = IMAGENET_STD
    NUM_CLASSES = 7
    IGNORE_INDEX = 0

    def __init__(
        self,
        root,
        split="train",
        crop_size=512,
        training=False,
        crop_nums=1,
        split_file=None,
        norm="imagenet",
        augment="second",
    ):
        self.root = root
        self.split = split
        self.crop_size = int(crop_size)
        self.training = bool(training)
        self.crop_nums = max(1, int(crop_nums))
        self.norm = str(norm).strip().lower()
        self.augment = str(augment).strip().lower()
        if self.norm in {"imagenet", "image_net", "default"}:
            self.mean, self.std = self.IMAGENET_MEAN, self.IMAGENET_STD
        elif self.norm in {"second", "dataset"}:
            self.mean, self.std = self.SECOND_MEAN, self.SECOND_STD
        else:
            raise ValueError(f"Unsupported SECOND norm '{norm}'")
        if self.augment not in {"second", "current", "legacy", "legacy_6420"}:
            raise ValueError(f"Unsupported SECOND augment '{augment}'")
        pair_roots = _pair_roots(root, split)
        if not pair_roots:
            raise FileNotFoundError(
                f"SECOND directories not found under {root} for split '{split}'"
            )

        if split == "test":
            self.names = list_images(os.path.join(pair_roots[0], "im1"))
        else:
            split_lists = load_second_split(split_file)
            if split not in split_lists:
                raise ValueError(f"Unsupported SECOND split '{split}'")
            self.names = split_lists[split]

        self.pairs = []
        missing = []
        for name in self.names:
            paths = _locate_pair(pair_roots, name)
            if paths is None:
                missing.append(name)
            else:
                self.pairs.append(paths)
        if missing:
            preview = ", ".join(missing[:5])
            raise FileNotFoundError(
                f"SECOND split '{split}' is missing {len(missing)} pairs, e.g. {preview}"
            )

        extra_targets = {"mask2": "mask", "change": "mask"}
        if self.training and self.augment in {"legacy", "legacy_6420"}:
            self.spatial_aug = second_legacy_augment(self.crop_size, extra_targets=extra_targets)
            self.spectral_aug = None
        elif self.training:
            self.spatial_aug = second_spatial_augment(self.crop_size, extra_targets=extra_targets)
            self.spectral_aug = second_spectral_augment()
        else:
            self.spatial_aug = None
            self.spectral_aug = None

    def __len__(self):
        if self.training:
            return len(self.names) * self.crop_nums
        return len(self.names)

    def _load(self, idx):
        paths = self.pairs[idx]
        img1 = ensure_hwc3(read_image(paths["im1"]))
        img2 = ensure_hwc3(read_image(paths["im2"]))
        label1 = color_to_index(read_image(paths["label1"]), SECOND_PALETTE)
        label2 = color_to_index(read_image(paths["label2"]), SECOND_PALETTE)
        change = (label1 != label2).astype(np.int64)
        return img1, img2, label1, label2, change

    def __getitem__(self, idx):
        pair_idx = idx // self.crop_nums if self.training else idx
        name = self.names[pair_idx]
        img1, img2, label1, label2, change = self._load(pair_idx)
        if self.training:
            sample = self.spatial_aug(image=img1, image2=img2, mask=label1, mask2=label2, change=change)
            img1, img2 = sample["image"], sample["image2"]
            label1, label2, change = sample["mask"], sample["mask2"], sample["change"]
            if self.spectral_aug is not None:
                img1 = self.spectral_aug(image=img1)["image"]
                img2 = self.spectral_aug(image=img2)["image"]
        return {
            "img_t1": normalize_tensor(img1, self.mean, self.std),
            "img_t2": normalize_tensor(img2, self.mean, self.std),
            "label_t1": label1.astype(np.int64),
            "label_t2": label2.astype(np.int64),
            "label": change.astype(np.int64),
            "name": name,
        }

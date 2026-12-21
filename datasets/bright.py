import os

import numpy as np
from torch.utils.data import Dataset

from .common import (
    IMAGE_EXTS,
    ensure_hwc3,
    image_size,
    pad_to_window,
    read_image,
    sliding_positions,
    to_index_mask,
    train_augment,
)


def _read_split_list(root: str, split: str) -> list[str]:
    candidates = [
        os.path.join(root, "splitname", "standard_ML", f"{split}_set.txt"),
        os.path.join(root, "standard_ML", f"{split}_set.txt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                names = [ln.strip() for ln in f.readlines() if ln.strip()]
            return [os.path.splitext(n)[0] for n in names]
    pre_dir = os.path.join(root, "pre-event")
    if os.path.isdir(pre_dir):
        return [os.path.splitext(n)[0] for n in sorted(os.listdir(pre_dir)) if n.lower().endswith(IMAGE_EXTS)]
    return []


def _index_directory(directory: str) -> dict[str, str]:
    index = {}
    if not os.path.isdir(directory):
        return index
    for name in os.listdir(directory):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMAGE_EXTS:
            continue
        index[name] = os.path.join(directory, name)
        index.setdefault(stem, os.path.join(directory, name))
    return index


def _lookup(index: dict[str, str], base: str, extra_suffixes=()):
    stems = [base, base.replace("_pre_disaster", "_post_disaster"), base.replace("_pre_disaster", "_building_damage")]
    stems.extend(extra_suffixes)
    for stem in stems:
        if stem in index:
            return index[stem]
        for ext in IMAGE_EXTS:
            key = stem if stem.endswith(ext) else stem + ext
            if key in index:
                return index[key]
    return None


class BRIGHT(Dataset):
    """BRIGHT multimodal building-damage assessment.

    Expected layout:
        root/pre-event, root/post-event, root/target
        root/splitname/standard_ML/{train,val,test}_set.txt
    """

    MEAN_PRE = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    STD_PRE = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    MEAN_POST = np.array([19.25729969, 24.23937644, 22.72455696], dtype=np.float32)
    STD_POST = np.array([15.16593605, 18.27532921, 17.30868976], dtype=np.float32)
    NUM_CLASSES = 4

    def __init__(self, root, split="train", crop_size=512, training=False, crop_nums=4):
        self.root = root
        self.split = split
        self.crop_size = int(crop_size)
        self.training = bool(training)
        self.crop_nums = max(1, int(crop_nums))
        self.aug = train_augment(self.crop_size) if self.training else None
        pre_index = _index_directory(os.path.join(root, "pre-event"))
        post_index = _index_directory(os.path.join(root, "post-event"))
        label_index = _index_directory(os.path.join(root, "target"))
        self.entries = []
        for base in _read_split_list(root, split):
            pre = _lookup(pre_index, base, extra_suffixes=(base + "_pre_disaster", base + "_pre_event"))
            post = _lookup(post_index, base, extra_suffixes=(base + "_post_disaster", base + "_post_event"))
            label = _lookup(label_index, base, extra_suffixes=(base + "_building_damage",))
            if pre and post and label:
                self.entries.append({"name": base, "pre": pre, "post": post, "label": label})
        if not self.entries:
            raise FileNotFoundError(f"No BRIGHT samples found under {root} for split '{split}'")

        self.patch_index = None
        if not self.training:
            self.patch_index = []
            for idx, entry in enumerate(self.entries):
                h, w = image_size(entry["label"])
                H, W = max(h, self.crop_size), max(w, self.crop_size)
                for y in sliding_positions(H, self.crop_size):
                    for x in sliding_positions(W, self.crop_size):
                        self.patch_index.append((idx, y, x, h, w))
        self._cache_idx = None
        self._cache = None

    def __len__(self):
        if self.training:
            return len(self.entries) * self.crop_nums
        return len(self.patch_index)

    def _load_entry(self, entry):
        img_t1 = ensure_hwc3(read_image(entry["pre"])).astype(np.float32)
        img_t2 = ensure_hwc3(read_image(entry["post"])).astype(np.float32)
        label = to_index_mask(read_image(entry["label"])).astype(np.int64)
        img_t1 = (img_t1 - self.MEAN_PRE) / self.STD_PRE
        img_t2 = (img_t2 - self.MEAN_POST) / self.STD_POST
        return img_t1.astype(np.float32), img_t2.astype(np.float32), label

    def __getitem__(self, idx):
        if self.training:
            entry = self.entries[idx // self.crop_nums]
            img_t1, img_t2, label = self._load_entry(entry)
            sample = self.aug(image=img_t1, image2=img_t2, mask=label)
            img_t1, img_t2, label = sample["image"], sample["image2"], sample["mask"]
            return {
                "img_t1": np.transpose(img_t1.astype(np.float32), (2, 0, 1)),
                "img_t2": np.transpose(img_t2.astype(np.float32), (2, 0, 1)),
                "label": label.astype(np.int64),
                "name": entry["name"],
            }

        entry_idx, y, x, h, w = self.patch_index[idx]
        if self._cache_idx != entry_idx:
            self._cache = self._load_entry(self.entries[entry_idx])
            self._cache_idx = entry_idx
        img_t1, img_t2, label = self._cache
        img_t1 = pad_to_window(img_t1, self.crop_size)
        img_t2 = pad_to_window(img_t2, self.crop_size)
        label = pad_to_window(label, self.crop_size)
        return {
            "img_t1": np.transpose(img_t1[y:y + self.crop_size, x:x + self.crop_size], (2, 0, 1)),
            "img_t2": np.transpose(img_t2[y:y + self.crop_size, x:x + self.crop_size], (2, 0, 1)),
            "label": label[y:y + self.crop_size, x:x + self.crop_size].astype(np.int64),
            "name": self.entries[entry_idx]["name"],
            "window": np.array([y, x, h, w, self.crop_size], dtype=np.int32),
        }

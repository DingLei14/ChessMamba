import os

import numpy as np
from torch.utils.data import Dataset

from .common import (
    ensure_hwc3,
    image_size,
    list_images,
    pad_to_window,
    read_image,
    sliding_positions,
    to_index_mask,
    train_augment,
)


class DeltaSN6(Dataset):
    """Delta-SN6 multimodal multiclass change detection.

    Expected layout:
        root/train|val|test/{opt,sar,label}/*

    Labels are single-channel index maps:
        0 BG, 1 AB, 2 AR, 3 AW, 4 DB, 5 DR, 6 DW
    """

    MEAN_OPT = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD_OPT = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    NUM_CLASSES = 7
    CLASS_NAMES = ["BG", "AB", "AR", "AW", "DB", "DR", "DW"]

    def __init__(self, root, split="train", crop_size=512, training=False, crop_nums=4):
        self.root = root
        self.split = split
        self.crop_size = int(crop_size)
        self.training = bool(training)
        self.crop_nums = max(1, int(crop_nums))
        self.dir_opt = os.path.join(root, split, "opt")
        self.dir_sar = os.path.join(root, split, "sar")
        self.dir_label = os.path.join(root, split, "label")
        if not os.path.isdir(self.dir_opt):
            raise FileNotFoundError(f"Delta-SN6 split directory not found: {self.dir_opt}")
        self.names = list_images(self.dir_opt)
        self.aug = train_augment(self.crop_size) if self.training else None
        self.patch_index = None
        if not self.training:
            self.patch_index = []
            for idx, name in enumerate(self.names):
                h, w = image_size(os.path.join(self.dir_label, name))
                H, W = max(h, self.crop_size), max(w, self.crop_size)
                for y in sliding_positions(H, self.crop_size):
                    for x in sliding_positions(W, self.crop_size):
                        self.patch_index.append((idx, y, x, h, w))

    def __len__(self):
        if self.training:
            return len(self.names) * self.crop_nums
        return len(self.patch_index)

    def _match(self, directory, name):
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
        stem = os.path.splitext(name)[0]
        for cand in os.listdir(directory):
            if os.path.splitext(cand)[0] == stem:
                return os.path.join(directory, cand)
        raise FileNotFoundError(f"Cannot match '{name}' in {directory}")

    def _load(self, name):
        opt = ensure_hwc3(read_image(self._match(self.dir_opt, name))).astype(np.float32)
        sar = ensure_hwc3(read_image(self._match(self.dir_sar, name))).astype(np.float32)
        label = to_index_mask(read_image(self._match(self.dir_label, name))).astype(np.int64)
        if opt.max() > 1.5:
            opt = opt / 255.0
        opt = (opt - self.MEAN_OPT) / self.STD_OPT
        if sar.max() > 10:
            sar = sar / 255.0
        sar = (sar - sar.mean()) / (sar.std() + 1e-6)
        return opt.astype(np.float32), sar.astype(np.float32), label

    def __getitem__(self, idx):
        if self.training:
            name = self.names[idx // self.crop_nums]
            opt, sar, label = self._load(name)
            sample = self.aug(image=opt, image2=sar, mask=label)
            opt, sar, label = sample["image"], sample["image2"], sample["mask"]
            return {
                "img_t1": np.transpose(opt.astype(np.float32), (2, 0, 1)),
                "img_t2": np.transpose(sar.astype(np.float32), (2, 0, 1)),
                "label": label.astype(np.int64),
                "name": name,
            }

        img_idx, y, x, h, w = self.patch_index[idx]
        name = self.names[img_idx]
        opt, sar, label = self._load(name)
        opt = pad_to_window(opt, self.crop_size)
        sar = pad_to_window(sar, self.crop_size)
        label = pad_to_window(label, self.crop_size)
        return {
            "img_t1": np.transpose(opt[y:y + self.crop_size, x:x + self.crop_size], (2, 0, 1)),
            "img_t2": np.transpose(sar[y:y + self.crop_size, x:x + self.crop_size], (2, 0, 1)),
            "label": label[y:y + self.crop_size, x:x + self.crop_size].astype(np.int64),
            "name": name,
            "window": np.array([y, x, h, w, self.crop_size], dtype=np.int32),
        }

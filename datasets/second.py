import os

import numpy as np
from torch.utils.data import Dataset

from .common import (
    color_to_index,
    ensure_hwc3,
    list_images,
    normalize_tensor,
    read_image,
    second_train_augment,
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


class SECOND(Dataset):
    """SECOND semantic change detection.

    Expected layout:
        root/train|val|test/{im1,im2,label1,label2}/*.png
    """

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    NUM_CLASSES = 7

    def __init__(self, root, split="train", crop_size=512, training=False, crop_nums=1):
        self.root = root
        self.split = split
        self.crop_size = int(crop_size)
        self.training = bool(training)
        self.crop_nums = max(1, int(crop_nums))
        self.dir_im1 = os.path.join(root, split, "im1")
        if not os.path.isdir(self.dir_im1):
            raise FileNotFoundError(f"SECOND split directory not found: {self.dir_im1}")
        self.names = list_images(self.dir_im1)
        self.aug = (
            second_train_augment(self.crop_size, extra_targets={"mask2": "mask", "change": "mask"})
            if self.training
            else None
        )

    def __len__(self):
        if self.training:
            return len(self.names) * self.crop_nums
        return len(self.names)

    def _load(self, name):
        img1 = ensure_hwc3(read_image(os.path.join(self.root, self.split, "im1", name)))
        img2 = ensure_hwc3(read_image(os.path.join(self.root, self.split, "im2", name)))
        label1 = color_to_index(read_image(os.path.join(self.root, self.split, "label1", name)), SECOND_PALETTE)
        label2 = color_to_index(read_image(os.path.join(self.root, self.split, "label2", name)), SECOND_PALETTE)
        # SECOND unchanged pixels are usually 0, but some maps keep the same
        # land-cover class at both times. Treat any non-zero semantic label as change.
        change = ((label1 != 0) | (label2 != 0)).astype(np.int64)
        return img1, img2, label1, label2, change

    def __getitem__(self, idx):
        name = self.names[idx // self.crop_nums] if self.training else self.names[idx]
        img1, img2, label1, label2, change = self._load(name)
        if self.training:
            sample = self.aug(image=img1, image2=img2, mask=label1, mask2=label2, change=change)
            img1, img2 = sample["image"], sample["image2"]
            label1, label2, change = sample["mask"], sample["mask2"], sample["change"]
        return {
            "img_t1": normalize_tensor(img1, self.MEAN, self.STD),
            "img_t2": normalize_tensor(img2, self.MEAN, self.STD),
            "label_t1": label1.astype(np.int64),
            "label_t2": label2.astype(np.int64),
            "label": change.astype(np.int64),
            "name": name,
        }

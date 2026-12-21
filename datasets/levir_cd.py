import os

import numpy as np
from torch.utils.data import Dataset

from .common import (
    ensure_hwc3,
    image_size,
    list_images,
    normalize_tensor,
    pad_to_window,
    read_image,
    sliding_positions,
    to_index_mask,
    train_augment,
)


class LevirCD(Dataset):
    """LEVIR-CD binary change detection.

    Expected layout:
        root/train|val|test/{A,B,label}/*.png
    """

    MEAN_A = np.array([0.44216794, 0.43781301, 0.37208384], dtype=np.float32)
    MEAN_B = np.array([0.33202657, 0.32667918, 0.27860367], dtype=np.float32)
    STD_A = np.array([0.21925461, 0.20406014, 0.18422824], dtype=np.float32)
    STD_B = np.array([0.15625513, 0.14935619, 0.14224429], dtype=np.float32)

    def __init__(self, root, split="train", crop_size=512, training=False, crop_nums=4):
        self.root = root
        self.split = split
        self.crop_size = int(crop_size)
        self.training = bool(training)
        self.crop_nums = max(1, int(crop_nums))
        self.dir_a = os.path.join(root, split, "A")
        self.dir_b = os.path.join(root, split, "B")
        self.dir_label = os.path.join(root, split, "label")
        if not os.path.isdir(self.dir_a):
            raise FileNotFoundError(f"LEVIR-CD split directory not found: {self.dir_a}")
        self.names = list_images(self.dir_a)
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

    def _load(self, name):
        img_a = ensure_hwc3(read_image(os.path.join(self.dir_a, name)))
        img_b = ensure_hwc3(read_image(os.path.join(self.dir_b, name)))
        label = to_index_mask(read_image(os.path.join(self.dir_label, name)))
        label = (label > 0).astype(np.int64)
        return img_a, img_b, label

    def __getitem__(self, idx):
        if self.training:
            name = self.names[idx // self.crop_nums]
            img_a, img_b, label = self._load(name)
            sample = self.aug(image=img_a, image2=img_b, mask=label)
            img_a, img_b, label = sample["image"], sample["image2"], sample["mask"]
            return {
                "img_t1": normalize_tensor(img_a, self.MEAN_A, self.STD_A),
                "img_t2": normalize_tensor(img_b, self.MEAN_B, self.STD_B),
                "label": label.astype(np.int64),
                "name": name,
            }

        img_idx, y, x, h, w = self.patch_index[idx]
        name = self.names[img_idx]
        img_a, img_b, label = self._load(name)
        img_a = pad_to_window(img_a, self.crop_size)
        img_b = pad_to_window(img_b, self.crop_size)
        label = pad_to_window(label, self.crop_size)
        return {
            "img_t1": normalize_tensor(img_a[y:y + self.crop_size, x:x + self.crop_size], self.MEAN_A, self.STD_A),
            "img_t2": normalize_tensor(img_b[y:y + self.crop_size, x:x + self.crop_size], self.MEAN_B, self.STD_B),
            "label": label[y:y + self.crop_size, x:x + self.crop_size].astype(np.int64),
            "name": name,
            "window": np.array([y, x, h, w, self.crop_size], dtype=np.int32),
        }

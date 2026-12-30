import os
import random

import numpy as np
import torch
import yaml

from .metrics import BinaryMetrics, MulticlassMetrics, SCDMetrics


def load_config(path, overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def poly_lr(base_lr, curr_iter, max_iter, power=1.5, warmup_iters=0):
    warmup_iters = max(0, int(warmup_iters))
    max_iter = max(1, int(max_iter))
    curr_iter = max(0, int(curr_iter))
    if warmup_iters > 0 and curr_iter < warmup_iters:
        return base_lr * float(curr_iter + 1) / float(warmup_iters)
    remain = max(1, max_iter - warmup_iters)
    progress = (curr_iter - warmup_iters) / float(remain)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * ((1.0 - progress) ** power)


def to_device(batch, device):
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def flip_pair(img_t1, img_t2, mode):
    if mode == "v":
        return torch.flip(img_t1, dims=[-2]), torch.flip(img_t2, dims=[-2])
    if mode == "h":
        return torch.flip(img_t1, dims=[-1]), torch.flip(img_t2, dims=[-1])
    if mode == "hv":
        return torch.flip(img_t1, dims=[-2, -1]), torch.flip(img_t2, dims=[-2, -1])
    return img_t1, img_t2


def unflip(tensor, mode):
    if mode == "v":
        return torch.flip(tensor, dims=[-2])
    if mode == "h":
        return torch.flip(tensor, dims=[-1])
    if mode == "hv":
        return torch.flip(tensor, dims=[-2, -1])
    return tensor


@torch.no_grad()
def predict_batch(model, img_t1, img_t2, task, tta=False):
    modes = ["id", "v", "h", "hv"] if tta else ["id"]
    outputs = None
    for mode in modes:
        x1, x2 = flip_pair(img_t1, img_t2, mode)
        pred = model(x1, x2)
        if task == "scd":
            pred = tuple(unflip(p, mode) for p in pred)
            if outputs is None:
                outputs = [p.clone() for p in pred[:2]]
                change_probs = [torch.sigmoid(pred[2])]
            else:
                outputs = [a + b for a, b in zip(outputs, pred[:2])]
                change_probs.append(torch.sigmoid(pred[2]))
        else:
            pred = unflip(pred, mode)
            outputs = pred if outputs is None else outputs + pred
    if task == "scd":
        sem_t1 = outputs[0] / len(modes)
        sem_t2 = outputs[1] / len(modes)
        change_prob = torch.stack(change_probs, dim=0).mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        change_logits = torch.log(change_prob / (1.0 - change_prob))
        return sem_t1, sem_t2, change_logits
    return outputs / len(modes)


class SlidingAssembler:
    """Average overlapping window logits and copy labels back to original size."""

    def __init__(self):
        self.logits = {}
        self.labels = {}

    def update(self, name, logit, label, window):
        y, x, h, w, crop = [int(v) for v in window]
        if name not in self.logits:
            channels = logit.shape[0]
            canvas_h, canvas_w = max(h, crop), max(w, crop)
            self.logits[name] = {
                "sum": np.zeros((channels, canvas_h, canvas_w), dtype=np.float32),
                "cnt": np.zeros((canvas_h, canvas_w), dtype=np.float32),
                "hw": (h, w),
            }
            self.labels[name] = np.zeros((h, w), dtype=np.int64)
        item = self.logits[name]
        item["sum"][:, y:y + crop, x:x + crop] += logit
        item["cnt"][y:y + crop, x:x + crop] += 1.0
        hh = min(crop, h - y)
        ww = min(crop, w - x)
        if hh > 0 and ww > 0:
            self.labels[name][y:y + hh, x:x + ww] = label[:hh, :ww]

    def items(self):
        for name, item in self.logits.items():
            h, w = item["hw"]
            cnt = np.maximum(item["cnt"], 1e-6)
            logit = (item["sum"] / cnt)[:, :h, :w]
            yield name, logit, self.labels[name]


def scd_predictions(sem_t1, sem_t2, change_logits):
    change = (torch.sigmoid(change_logits) >= 0.5).cpu().numpy()
    pred_t1 = sem_t1.argmax(1).cpu().numpy()
    pred_t2 = sem_t2.argmax(1).cpu().numpy()
    masked = []
    for i in range(pred_t1.shape[0]):
        mask = change[i].squeeze().astype(np.uint8)
        masked.append((pred_t1[i] * mask, pred_t2[i] * mask))
    return masked


@torch.no_grad()
def evaluate_loader(model, loader, cfg, device, tta=False):
    model.eval()
    task = cfg["task"]
    if task == "bcd":
        meter = BinaryMetrics()
    elif task == "scd":
        meter = SCDMetrics(cfg["num_classes"])
    else:
        meter = MulticlassMetrics(cfg["num_classes"])

    assembler = SlidingAssembler()
    for batch in loader:
        names = batch["name"]
        windows = batch.get("window")
        batch_dev = to_device(batch, device)
        pred = predict_batch(
            model, batch_dev["img_t1"].float(), batch_dev["img_t2"].float(), task, tta=tta
        )
        if task == "scd":
            pairs = scd_predictions(*pred)
            label_t1 = as_numpy(batch["label_t1"])
            label_t2 = as_numpy(batch["label_t2"])
            for i, (pred_t1, pred_t2) in enumerate(pairs):
                meter.update(pred_t1, pred_t2, label_t1[i], label_t2[i])
            continue

        logits = as_numpy(pred)
        labels = as_numpy(batch["label"])
        if windows is None:
            for i in range(logits.shape[0]):
                if task == "bcd":
                    prob = 1.0 / (1.0 + np.exp(-logits[i, 0]))
                    meter.update((prob >= 0.5).astype(np.uint8), labels[i])
                else:
                    meter.update(logits[i].argmax(0), labels[i])
            continue

        windows = as_numpy(windows)
        for i, name in enumerate(names):
            assembler.update(name, logits[i], labels[i], windows[i])

    if task != "scd" and assembler.logits:
        for _, logit, label in assembler.items():
            if task == "bcd":
                prob = 1.0 / (1.0 + np.exp(-logit[0]))
                meter.update((prob >= 0.5).astype(np.uint8), label)
            else:
                meter.update(logit.argmax(0), label)
    return meter.compute()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

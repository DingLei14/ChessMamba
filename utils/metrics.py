import math

import numpy as np
from scipy import stats


class BinaryMetrics:
    def __init__(self):
        self.tp = self.tn = self.fp = self.fn = 0.0

    def update(self, pred, label):
        pred = np.asarray(pred).astype(np.uint8).reshape(-1)
        label = np.asarray(label).astype(np.uint8).reshape(-1)
        self.tp += float(np.logical_and(pred == 1, label == 1).sum())
        self.tn += float(np.logical_and(pred == 0, label == 0).sum())
        self.fp += float(np.logical_and(pred == 1, label == 0).sum())
        self.fn += float(np.logical_and(pred == 0, label == 1).sum())

    def compute(self):
        eps = 1e-10
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        iou_neg = self.tn / (self.tn + self.fp + self.fn + eps)
        oa = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        f1 = 0.0 if precision + recall == 0 else float(stats.hmean([precision, recall]))
        return {
            "oa": oa,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "miou": 0.5 * (iou + iou_neg),
        }


class MulticlassMetrics:
    def __init__(self, num_classes: int):
        self.num_classes = int(num_classes)
        self.hist = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, pred, label):
        pred = np.asarray(pred).astype(np.int64).reshape(-1)
        label = np.asarray(label).astype(np.int64).reshape(-1)
        mask = (label >= 0) & (label < self.num_classes)
        bins = self.num_classes * label[mask] + pred[mask]
        self.hist += np.bincount(bins, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)

    def compute(self):
        eps = 1e-7
        tp = np.diag(self.hist).astype(np.float64)
        iou = tp / (self.hist.sum(0) + self.hist.sum(1) - tp + eps)
        oa = tp.sum() / (self.hist.sum() + eps)
        change_tp = tp[1:].sum()
        change_fn = self.hist[1:, :].sum() - change_tp
        change_fp = self.hist[:, 1:].sum() - change_tp
        f_loc = 2 * change_tp / (2 * change_tp + change_fp + change_fn + eps)
        f1 = []
        for c in range(1, self.num_classes):
            p = tp[c] / (self.hist[:, c].sum() + eps)
            r = tp[c] / (self.hist[c, :].sum() + eps)
            f1.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
        return {
            "oa": float(oa),
            "miou": float(np.nanmean(iou)),
            "iou_per_class": iou.tolist(),
            "f1_loc": float(f_loc),
            "f1_clf": float(np.mean(f1) if f1 else 0.0),
            "f1": float(np.mean(f1) if f1 else 0.0),
        }


def _kappa(hist):
    if hist.sum() == 0:
        return 0.0
    po = np.diag(hist).sum() / hist.sum()
    pe = np.matmul(hist.sum(1), hist.sum(0).T) / hist.sum() ** 2
    if pe == 1:
        return 0.0
    return (po - pe) / (1 - pe)


class SCDMetrics:
    def __init__(self, num_classes: int = 7):
        self.num_classes = int(num_classes)
        self.hist = np.zeros((self.num_classes, self.num_classes), dtype=np.float64)

    def update(self, pred_t1, pred_t2, label_t1, label_t2):
        pred = np.concatenate([np.asarray(pred_t1).reshape(-1), np.asarray(pred_t2).reshape(-1)])
        label = np.concatenate([np.asarray(label_t1).reshape(-1), np.asarray(label_t2).reshape(-1)])
        mask = (label >= 0) & (label < self.num_classes)
        bins = self.num_classes * label[mask].astype(np.int64) + pred[mask].astype(np.int64)
        self.hist += np.bincount(bins, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)

    def compute(self):
        binary = np.zeros((2, 2), dtype=np.float64)
        binary[0, 0] = self.hist[0, 0]
        binary[0, 1] = self.hist.sum(1)[0] - self.hist[0, 0]
        binary[1, 0] = self.hist.sum(0)[0] - self.hist[0, 0]
        binary[1, 1] = self.hist[1:, 1:].sum()
        iou = np.diag(binary) / (binary.sum(0) + binary.sum(1) - np.diag(binary) + 1e-10)
        miou = float(np.mean(iou))
        oa = float(np.diag(self.hist).sum() / (self.hist.sum() + 1e-10))
        hist = self.hist.copy()
        hist[0, 0] = 0
        sek = float(_kappa(hist) * math.exp(iou[1] - 1))
        pixel_sum = self.hist.sum()
        change_pred_sum = pixel_sum - self.hist.sum(1)[0]
        change_label_sum = pixel_sum - self.hist.sum(0)[0]
        sc_tp = np.diag(self.hist[1:, 1:]).sum()
        sc_precision = 0.0 if change_pred_sum == 0 else sc_tp / change_pred_sum
        sc_recall = 0.0 if change_label_sum == 0 else sc_tp / change_label_sum
        fscd = 0.0 if sc_precision + sc_recall == 0 else float(stats.hmean([sc_precision, sc_recall]))
        return {
            "oa": oa,
            "miou": miou,
            "sek": sek,
            "fscd": fscd,
            "iou": float(iou[1]),
        }

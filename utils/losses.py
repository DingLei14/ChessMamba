import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticConsistencyLoss(nn.Module):
    """Encourage semantic agreement on unchanged pixels."""

    def __init__(self, ignore_first_index: bool = True):
        super().__init__()
        self.ignore_first_index = bool(ignore_first_index)
        self.loss_f = nn.CosineEmbeddingLoss(margin=0.0, reduction="mean")

    def forward(self, logits_t1, logits_t2, change_mask):
        if self.ignore_first_index:
            logits_t1 = logits_t1[:, 1:]
            logits_t2 = logits_t2[:, 1:]
        b, c, h, w = logits_t1.size()
        x1 = F.softmax(logits_t1, dim=1).permute(0, 2, 3, 1).reshape(b * h * w, c)
        x2 = F.softmax(logits_t2, dim=1).permute(0, 2, 3, 1).reshape(b * h * w, c)
        change = change_mask.reshape(b * h * w).bool()
        target = (~change).float() - change.float()
        return self.loss_f(x1, x2, target)


class WeightedBCEWithLogits(nn.Module):
    """Positive/negative reweighted BCE used by the original SECOND trainer."""

    def __init__(self, weight_pos=0.25, weight_neg=0.75, eps=1e-12):
        super().__init__()
        self.weight_pos = weight_pos
        self.weight_neg = weight_neg
        self.eps = eps

    def forward(self, logit_pixel, truth_pixel):
        logit = logit_pixel.reshape(-1)
        truth = truth_pixel.reshape(-1)
        loss = F.binary_cross_entropy_with_logits(logit, truth, reduction="none")
        pos_mask = (truth > 0.5).float()
        neg_mask = (truth < 0.5).float()
        pos_num = pos_mask.sum() + self.eps
        neg_num = neg_mask.sum() + self.eps
        weighted_loss = (self.weight_pos * pos_mask * loss) / pos_num + (
            self.weight_neg * neg_mask * loss
        ) / neg_num
        return weighted_loss.sum()

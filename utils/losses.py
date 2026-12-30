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

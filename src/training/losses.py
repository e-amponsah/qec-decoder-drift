"""
src/training/losses.py

Class-imbalance-aware loss functions for the supervised decoders (GNN and
Transformer).

At the baseline physical error rate (p_train = 0.001), a logical error only
occurs on roughly 3 to 4 percent of shots (see the SyndromeDataset.summary()
output printed during data generation). A model trained with plain
BCEWithLogitsLoss on this data can minimize its loss almost entirely by
predicting "no logical error" on every shot -- it collapses to the majority
class and never actually learns the minority (logical error) pattern.

Two remedies are provided here:
  - FocalLoss: down-weights easy, already-well-classified examples (mostly
    majority-class shots) so the loss is dominated by hard examples, which
    are disproportionately the rare minority-class shots.
  - compute_pos_weight: a simpler alternative, a single scalar that scales
    up the loss contribution of positive (logical error) examples in
    ordinary BCEWithLogitsLoss, proportional to how rare they are.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalLoss(nn.Module):
    """
    Binary focal loss (Lin et al., 2017), operating on raw logits.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t is the model's estimated probability for the *true* class.
    Easy examples (p_t close to 1) get their loss scaled down by (1-p_t)^gamma;
    hard examples (p_t close to 0, i.e. the model is confidently wrong) keep
    almost their full loss. gamma=0 recovers plain (optionally class-weighted)
    binary cross-entropy.

    Args:
        gamma: Focusing parameter. Higher values downweight easy examples
               more aggressively. 2.0 is the standard default from the paper.
        pos_weight: Optional scalar (or tensor) upweighting the positive
               (minority, logical-error) class, same semantics as
               nn.BCEWithLogitsLoss's pos_weight.
        reduction: "mean", "sum", or "none".
    """

    def __init__(self, gamma: float = 2.0, pos_weight: float = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none",
        )
        # p_t = probability assigned to the true class
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_term = (1.0 - p_t).clamp(min=0.0) ** self.gamma
        loss = focal_term * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def compute_pos_weight(observables: np.ndarray, eps: float = 1e-6) -> float:
    """
    Compute a BCEWithLogitsLoss-style pos_weight from a label array, i.e.
    (count of negatives) / (count of positives). A dataset where only 3.5%
    of shots are positive gets pos_weight ~= 27.6, which scales up the
    gradient contribution of each positive example enough that the loss
    can no longer be minimized by ignoring the minority class.

    Args:
        observables: array of 0/1 (or bool) labels.
        eps: floor to avoid division by zero when there are no positives
             in a (very small, e.g. dry-run) batch.

    Returns:
        Scalar pos_weight.
    """
    observables = np.asarray(observables).astype(np.float32).reshape(-1)
    n_pos = float(observables.sum())
    n_neg = float(len(observables) - n_pos)
    return n_neg / max(n_pos, eps)


def build_loss(loss_type: str, pos_weight: float = None, focal_gamma: float = 2.0) -> nn.Module:
    """
    Construct the configured loss function.

    Args:
        loss_type:   "focal" or "bce" (plain, optionally pos_weight-scaled
                     BCEWithLogitsLoss).
        pos_weight:  Positive-class weight (see compute_pos_weight). Used by
                     both loss types.
        focal_gamma: Focusing parameter for "focal".
    """
    if loss_type == "focal":
        return FocalLoss(gamma=focal_gamma, pos_weight=pos_weight)
    elif loss_type == "bce":
        pw = torch.tensor(float(pos_weight)) if pos_weight is not None else None
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    raise ValueError(f"Unknown loss_type: {loss_type!r} (expected 'focal' or 'bce')")

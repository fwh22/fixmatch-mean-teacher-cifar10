"""Losses and state updates, independent of datasets and training scripts."""
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def fixmatch_loss(weak: Tensor, strong: Tensor, threshold: float) -> tuple[Tensor, Tensor]:
    """Return masked cross-entropy and the fraction of accepted examples.

    The denominator is the size of the whole unlabeled batch, including
    low-confidence examples. Only the strong branch receives gradients.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("confidence threshold must be in [0, 1]")
    with torch.no_grad():
        confidence, target = weak.softmax(dim=1).max(dim=1)
        keep = (confidence >= threshold).to(strong.dtype)
    per_sample = F.cross_entropy(strong, target, reduction="none")
    return (per_sample * keep).mean(), keep.mean()


def consistency_loss(student: Tensor, teacher: Tensor) -> Tensor:
    """Mean of squared probability differences over examples AND classes."""
    return F.mse_loss(student.softmax(1), teacher.detach().softmax(1))


def make_ema(student: nn.Module) -> nn.Module:
    return deepcopy(student).requires_grad_(False).eval()


@torch.no_grad()
def update_ema(teacher: nn.Module, student: nn.Module, decay: float, step: int) -> None:
    """Update after the optimizer step. The first step has index one.

    Cap decay early to avoid retaining too much of the initialization.
    BatchNorm buffers are copied directly, including integer counters.
    """
    if step < 1 or not 0.0 <= decay < 1.0:
        raise ValueError("need step >= 1 and 0 <= decay < 1")
    alpha = min(decay, 1.0 - 1.0 / step)
    for target, source in zip(teacher.parameters(), student.parameters(), strict=True):
        target.lerp_(source, 1.0 - alpha)
    for target, source in zip(teacher.buffers(), student.buffers(), strict=True):
        target.copy_(source)

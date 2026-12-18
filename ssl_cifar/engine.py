"""Shared training and evaluation steps for the three experiments."""
import math

import torch
import torch.nn.functional as F

from .methods import consistency_loss, fixmatch_loss, update_ema


def losses(method, model, ema, x, y, views, threshold):
    """Supervised CE, unsupervised term and (FixMatch only) mask fraction."""
    if method == "supervised":
        return F.cross_entropy(model(x), y), x.new_zeros(()), None
    first, second = views
    if method == "fixmatch":
        logits = model(torch.cat([x, first, second]))
        labeled, weak, strong = logits.split([len(x), len(first), len(second)])
        unsup, fraction = fixmatch_loss(weak, strong, threshold)
        return F.cross_entropy(labeled, y), unsup, fraction
    if method == "mean-teacher":
        labeled, student = model(torch.cat([x, first])).split([len(x), len(first)])
        with torch.no_grad():
            teacher = ema(second)
        return F.cross_entropy(labeled, y), consistency_loss(student, teacher), None
    raise ValueError(method)


def train_epoch(cfg, epoch, model, ema, optimizer, scheduler, labeled, unlabeled, device):
    model.train()
    ema.eval()
    pairs = iter(unlabeled) if unlabeled is not None else None
    totals = torch.zeros(4, device=device)
    for batch_idx, (x, y) in enumerate(labeled):
        step = epoch * cfg.steps + batch_idx + 1
        x, y = x.to(device), y.to(device)
        views = None if pairs is None else tuple(v.to(device) for v in next(pairs))
        optimizer.zero_grad(set_to_none=True)
        supervised, unsup, keep = losses(cfg.method, model, ema, x, y, views, cfg.threshold)
        weight = cfg.lambda_u
        if cfg.method == "mean-teacher" and cfg.ramp_epochs > 0:
            progress = min(1., step / (cfg.steps * cfg.ramp_epochs))
            weight *= math.exp(-5 * (1 - progress) ** 2)
        total = supervised + weight * unsup
        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        total.backward()
        optimizer.step()
        update_ema(ema, model, cfg.ema_decay, step)
        scheduler.step()
        totals[:3] += torch.stack([total, supervised, unsup]).detach()
        if keep is not None:
            totals[3] += keep
    loss, ce, ul, mask = (totals / cfg.steps).tolist()
    return {"loss": loss, "supervised_ce": ce, "unlabeled_loss": ul,
            "accepted_fraction": mask if cfg.method == "fixmatch" else None}


@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct, count = 0, 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1)
        correct += int((pred == y.to(device)).sum().item())
        count += y.numel()
    return correct / count

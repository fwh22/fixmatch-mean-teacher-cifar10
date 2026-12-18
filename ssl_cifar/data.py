"""A reproducible split and data views for labeled and unlabeled examples."""
from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision import datasets, transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


@dataclass
class Split:
    labeled: np.ndarray
    unlabeled: np.ndarray
    validation: np.ndarray


def balanced_split(targets, labeled: int, validation: int, seed: int) -> Split:
    """Use class IDs only to construct the partition, never as unlabeled targets."""
    labels = np.asarray(targets)
    classes = np.unique(labels)
    if len(classes) != 10 or any(n < 10 or n % 10 for n in (labeled, validation)):
        raise ValueError("CIFAR-10 needs positive multiples of 10 for labeled and validation counts")
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    v, l = validation // 10, labeled // 10
    for cls in classes:
        idx = rng.permutation(np.flatnonzero(labels == cls))
        if len(idx) <= v + l:
            raise ValueError("leave at least one unlabeled example per class")
        parts[0].extend(idx[v:v + l])
        parts[1].extend(idx[v + l:])
        parts[2].extend(idx[:v])
    return Split(*(np.asarray(p, dtype=np.int64) for p in parts))


class ToyImages(Dataset):
    """Procedural 32x32 RGB images for a self-contained offline smoke test."""
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.targets = np.repeat(np.arange(10), 12).tolist()
        self.data = rng.integers(0, 120, (120, 32, 32, 3), dtype=np.uint8)
        for image, label in zip(self.data, self.targets):
            offset = 2 + 2 * label
            image[:, offset:offset + 8, label % 3] = 230

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return Image.fromarray(self.data[idx]), self.targets[idx]


def images(root, train, smoke, download=False):
    if smoke:
        return ToyImages(0 if train else 1)
    return datasets.CIFAR10(root=root, train=train, download=download)


def transform(kind):
    if kind not in ("weak", "strong", "eval"):
        raise ValueError(kind)
    ops = []
    if kind != "eval":
        ops += [transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4, padding_mode="reflect")]
    if kind == "strong":
        ops.append(transforms.RandAugment(num_ops=2, magnitude=10))
    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


class View(Dataset):
    """A two-view dataset returns two images only, with no class ID."""
    def __init__(self, base, indices, first, second=None):
        self.base, self.indices = base, indices
        self.first, self.second = first, second

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image, label = self.base[int(self.indices[i])]
        if self.second is None:
            return self.first(image), label
        return self.first(image), self.second(image)


def sampled_loader(dataset, batch, steps, workers, seed):
    # Independent generators keep the sequence of labeled IDs fixed across methods.
    sampler = RandomSampler(dataset, replacement=True, num_samples=steps * batch,
                            generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed + 1),
                      persistent_workers=workers > 0)


def training_loaders(cfg, raw, split):
    labeled = View(raw, split.labeled, transform("weak"))
    batches = sampled_loader(labeled, cfg.batch_size, cfg.steps, cfg.workers, cfg.seed + 11)
    unsup = None
    if cfg.method != "supervised":
        second = "strong" if cfg.method == "fixmatch" else "weak"
        pairs = View(raw, split.unlabeled, transform("weak"), transform(second))
        unsup = sampled_loader(pairs, cfg.batch_size * cfg.mu, cfg.steps,
                               cfg.workers, cfg.seed + 29)
    val = View(raw, split.validation, transform("eval"))
    return batches, unsup, DataLoader(val, batch_size=128, num_workers=cfg.workers)


def test_loader(raw, workers=0):
    data = View(raw, range(len(raw)), transform("eval"))
    return DataLoader(data, batch_size=128, num_workers=workers)

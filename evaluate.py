"""Re-evaluate a local training run without training the model again."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ssl_cifar.data import View, balanced_split, images, test_loader, transform
from ssl_cifar.engine import accuracy
from ssl_cifar.models import build_model
from train import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing config.json and best.pt")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--test", action="store_true", help="use the test set instead of validation")
    a = parser.parse_args()
    cfg = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    device = resolve_device(a.device)
    if cfg["smoke"]:
        print("Synthetic data only. Scores are not CIFAR-10 results.")
    raw = images(a.data, train=not a.test, smoke=cfg["smoke"])
    if a.test:
        loader = test_loader(raw)
    else:
        split = balanced_split(raw.targets, cfg["labels"], cfg["val_size"], cfg["split_seed"])
        loader = DataLoader(View(raw, split.validation, transform("eval")), batch_size=128)
    model = build_model(cfg["model"])
    state = torch.load(a.run / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    metric = "test_accuracy" if a.test else "validation_accuracy"
    result = accuracy(model.to(device), loader, device)
    print(json.dumps({"method": cfg["method"], "seed": cfg["seed"], metric: result}))


if __name__ == "__main__":
    main()

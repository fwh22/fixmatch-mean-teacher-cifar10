"""Train, compare and verify CIFAR-10 classifiers. See README.md for examples."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, stdev

import numpy as np
import torch
import torchvision

from ssl_cifar.data import balanced_split, images, test_loader, training_loaders
from ssl_cifar.engine import accuracy, train_epoch
from ssl_cifar.methods import make_ema
from ssl_cifar.models import build_model

METHODS = ("supervised", "fixmatch", "mean-teacher")


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--method", choices=(*METHODS, "all"), default="all")
    p.add_argument("--model", choices=("tiny", "wrn28-2"), default="wrn28-2")
    p.add_argument("--data", type=Path, default=Path("data"), help="CIFAR-10 root")
    p.add_argument("--download", action="store_true", help="download CIFAR-10 if missing")
    p.add_argument("--smoke", action="store_true", help="use a tiny synthetic dataset and short CPU run")
    p.add_argument("--out", type=Path, help="new output directory (must not already exist)")
    p.add_argument("--test", action="store_true", help="score the selected checkpoint on the test split")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="training seeds")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--labels", type=int, default=250, help="labeled images across all classes")
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--steps", type=int, default=256, help="optimizer steps per epoch")
    p.add_argument("--batch-size", type=int, default=32, help="labeled batch size")
    p.add_argument("--mu", type=int, default=2, help="unlabeled to labeled batch size ratio")
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--threshold", type=float, default=0.95, help="FixMatch minimum confidence")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--lambda-u", type=float, help="unlabeled weight, default 1 for FixMatch and 30 for Mean Teacher")
    p.add_argument("--ramp-epochs", type=float, default=5.0, help="Mean Teacher consistency warmup")
    a = p.parse_args()
    if a.smoke:
        a.device, a.model, a.workers = "cpu", "tiny", 0
        a.labels, a.val_size, a.batch_size, a.mu = 20, 20, 4, 1
        a.epochs, a.steps, a.download = 2, 3, False
    if len(a.seeds) != len(set(a.seeds)) or any(s < 0 or s >= 2**32 for s in a.seeds):
        p.error("choose distinct training seeds between 0 and 2**32 - 1")
    if a.split_seed < 0 or min(a.epochs, a.steps, a.batch_size, a.mu) < 1 or a.workers < 0:
        p.error("check split seed, epochs, steps, batch size, mu and workers")
    if not 0 <= a.threshold <= 1 or not 0 <= a.ema_decay < 1:
        p.error("threshold must be in [0,1] and EMA decay in [0,1)")
    if a.lr <= 0 or a.ramp_epochs < 0 or (a.lambda_u is not None and a.lambda_u < 0):
        p.error("check learning rate, consistency weight and ramp duration")
    if a.out is None:
        a.out = Path("runs") / ("smoke" if a.smoke else "cifar10")
    if a.out.exists():
        p.error(f"{a.out} already exists. Choose a new --out directory.")
    return a


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(cfg, raw, split, path, device):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    path.mkdir(parents=True)
    cfg_data = {k: v for k, v in vars(cfg).items() if k not in ("data", "out", "seeds")}
    cfg_data.update(device=str(device), torch=str(torch.__version__), torchvision=torchvision.__version__)
    dump(path / "config.json", cfg_data)
    labeled, unlabeled, val = training_loaders(cfg, raw, split)
    model = build_model(cfg.model).to(device)
    ema = make_ema(model)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=.9,
                          nesterov=True, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs * cfg.steps)
    best, best_epoch = -1.0, 0
    checkpoint = path / "best.pt"
    with (path / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(cfg.epochs):
            metrics = train_epoch(cfg, epoch, model, ema, opt, scheduler,
                                  labeled, unlabeled, device)
            score = accuracy(ema, val, device)
            metrics.update(epoch=epoch + 1, validation_accuracy=score)
            log.write(json.dumps(metrics, allow_nan=False) + "\n")
            log.flush()
            if score > best:
                best, best_epoch = score, epoch + 1
                torch.save(ema.state_dict(), checkpoint)
            print(f"{cfg.method} seed={cfg.seed} epoch={epoch+1}/{cfg.epochs} "
                  f"loss={metrics['loss']:.4f} val={score:.2%}", flush=True)
    selected = build_model(cfg.model).to(device)
    selected.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    reloaded = accuracy(selected, val, device)
    if reloaded != best:
        raise RuntimeError(f"Validation mismatch after reload: {best} vs {reloaded}")
    result = dict(method=cfg.method, seed=cfg.seed, best_epoch=best_epoch, validation_accuracy=best)
    if cfg.test:
        holdout = images(cfg.data, train=False, smoke=cfg.smoke)
        result["test_accuracy"] = accuracy(selected, test_loader(holdout, cfg.workers), device)
    dump(path / "result.json", result)
    return result


def main():
    args = arguments()
    device = resolve_device(args.device)
    if args.smoke:
        torch.set_num_threads(min(2, torch.get_num_threads()))
        print("Offline synthetic test. Scores are not CIFAR-10 results.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    raw = images(args.data, train=True, smoke=args.smoke, download=args.download)
    split = balanced_split(raw.targets, args.labels, args.val_size, args.split_seed)
    args.out.mkdir(parents=True)
    indices = {k: v.tolist() for k, v in vars(split).items()}
    dump(args.out / "split.json", indices)
    report = {"dataset": "synthetic" if args.smoke else "CIFAR-10",
              "split_sha256": hashlib.sha256((args.out / "split.json").read_bytes()).hexdigest(),
              "runs": [], "summary": {}}
    for method in (METHODS if args.method == "all" else [args.method]):
        group = []
        for seed in args.seeds:
            cfg = argparse.Namespace(**vars(args))
            cfg.seed, cfg.method = seed, method
            if method == "supervised":
                cfg.lambda_u = 0.
            elif cfg.lambda_u is None:
                cfg.lambda_u = 30. if method == "mean-teacher" else 1.
            path = args.out / method / f"seed-{seed}"
            group.append(run(cfg, raw, split, path, device))
        report["runs"].extend(group)
        report["summary"][method] = {}
        for metric in (["validation_accuracy", "test_accuracy"] if args.test else ["validation_accuracy"]):
            scores = [r[metric] for r in group]
            report["summary"][method][metric] = {
                "mean": mean(scores), "sample_std": stdev(scores) if len(scores) > 1 else None,
            }
        dump(args.out / "summary.json", report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

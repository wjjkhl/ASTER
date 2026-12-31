import argparse
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.utils.data import DataLoader

from aster import ASTER, Recipe
from backbone import Encoder
from prepare import NAME, ROOT, SEED, ImageNet, write_file

BATCH_SIZE = 128


@dataclass(frozen=True)
class Plan:
    seed: int
    adapter_lr: float
    scorer_lr: float
    recipe: Recipe
    epochs: int = 10


PLANS = {
    4: Plan(24, 0.00085, 0.00014,
            Recipe(4, skip=16, tau0=0.003, kd=0.0008, token=0.0025, kd_temp=24576.0)),
    6: Plan(16, 0.00075, 0.00032,
            Recipe(6, skip=34, tau0=0.06, kd=0.002, token=0.0012, kd_temp=24576.0)),
    8: Plan(3, 0.00075, 0.00032,
            Recipe(8, skip=60, tau0=0.05, kd=0.003, token=0.0012, kd_temp=24576.0)),
}


def batches(base, args, role):
    data = ImageNet(args.assets, role, base.config, args.limit)
    return DataLoader(data, batch_size=args.batch_size, shuffle=role == "train",
                      generator=torch.Generator().manual_seed(SEED), num_workers=args.workers,
                      pin_memory=args.device.type == "cuda")


def trajectories(path, depth, minimum):
    routes = []
    for row in path.cpu().tolist():
        end = row.index(-1) if -1 in row else len(row)
        blocks = tuple(row[:end])
        if (end < minimum or blocks[0] != 0 or blocks[-1] != depth - 1
                or row[end:] != [-1] * (depth - end) or any(a >= b for a, b in pairwise(blocks))):
            raise ValueError(f"Invalid ASTER trajectory: {row}")
        routes.append(blocks)
    return routes


@torch.inference_mode()
def measure(base, net, loader, device):
    budget = net.cfg.layers if net is not None else base.depth
    if net is not None:
        net.eval()
    counts = Counter()
    seen = correct = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if net is None:
            logits = base(x)
            routes = [tuple(range(base.depth))] * len(y)
        else:
            logits, path = net(base, x)
            routes = trajectories(path, base.depth, budget)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits")
        pred = logits.argmax(1).cpu()
        correct += int(pred.eq(y).sum())
        counts.update(routes)
        seen += len(y)
    if not seen or seen != len(loader.dataset) or counts.total() != seen:
        raise ValueError("Incomplete evaluation")
    total = sum(len(p) * n for p, n in counts.items())
    route, peak = counts.most_common(1)[0]
    return dict(examples=seen, correct=correct, accuracy_pct=100 * correct / seen,
                total_blocks=total, avg_executed=total / seen, in_budget=total <= budget * seen,
                theoretical_speedup=base.depth * seen / total, unique_paths=len(counts),
                most_common_path=route, most_common_count=peak)


def lr_factor(step, horizon):
    warmup = min(10, horizon)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, horizon - warmup - 1)
    return .05 + .95 * (1 + math.cos(math.pi * progress)) / 2


def train_epoch(base, net, opt, loader, device, epoch, horizon):
    net.train()
    totals = torch.zeros(6, device=device, dtype=torch.float64)
    seen = 0
    for step, (x, y) in enumerate(loader):
        update = (epoch - 1) * len(loader) + step
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits, path, loss, parts = net(base, x, y, updates=update)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        n = len(y)
        opt.zero_grad(set_to_none=True)
        (loss * n).backward()
        factor = lr_factor(update, horizon)
        for group in opt.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    param.grad.div_(n)
            torch.nn.utils.clip_grad_norm_(group["params"], 1., error_if_nonfinite=True)
            group["lr"] = group["peak_lr"] * factor
        opt.step()
        totals[:3] += parts * n
        totals[3] += loss.detach() * n
        totals[4] += logits.detach().argmax(1).eq(y).sum()
        totals[5] += path.ge(0).sum()
        seen += n
        if (update + 1) % 50 == 0 or step + 1 == len(loader):
            ce, rl, kd, value, acc, depth = (totals / seen).tolist()
            print(json.dumps(dict(epoch=epoch, updates=update + 1, examples=seen, ce=ce, rl=rl, kd=kd,
                                  loss=value, train_acc=acc, avg_layers=depth)), flush=True)


def train(base, args):
    fit, dev = (batches(base, args, role) for role in ("train", "dev"))
    default = PLANS[args.target_layers]
    plan = replace(default, epochs=args.epochs, seed=default.seed if args.seed is None else args.seed)
    horizon = plan.epochs * len(fit)
    cfg = replace(plan.recipe, alpha=math.log(4) / max(1, horizon - 1))
    torch.manual_seed(plan.seed)
    net = ASTER(base.dim, base.depth, cfg).to(args.device)
    groups = [dict(params=module.parameters(), lr=lr, peak_lr=lr)
              for module, lr in ((net.adapter, plan.adapter_lr), (net.scorer, plan.scorer_lr))]
    opt = torch.optim.AdamW(groups, weight_decay=.01)
    args.out.mkdir(parents=True)
    rank = None
    for epoch in range(1, plan.epochs + 1):
        train_epoch(base, net, opt, fit, args.device, epoch, horizon)
        stats = measure(base, net, dev, args.device)
        candidate = stats["correct"], -stats["total_blocks"]
        if stats["in_budget"] and (rank is None or candidate > rank):
            rank = candidate
            with write_file(args.out / "best.pt") as out:
                torch.save(dict(layers=cfg.layers, policy=net.state_dict()), out)
        print(json.dumps(dict(epoch=epoch, split="dev", **stats)), flush=True)
    if rank is None:
        raise RuntimeError("No development checkpoint met the layer budget")


def load_policy(base, args):
    path = args.checkpoint or ROOT / "weights" / NAME / f"aster-{args.target_layers}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = PLANS[saved["layers"]].recipe
    net = ASTER(base.dim, base.depth, cfg).to(args.device)
    net.load_state_dict(saved["policy"])
    return net


def evaluate(base, args):
    net = load_policy(base, args) if args.mode == "eval" else None
    loader = batches(base, args, args.split)
    stats = measure(base, net, loader, args.device)
    layers = net.cfg.layers if net is not None else base.depth
    print(json.dumps(dict(model=NAME, split=args.split, layers=layers, **stats)))


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def parse_args():
    cli = argparse.ArgumentParser(
        description="Train or evaluate ASTER on the ImageNet-1K validation splits.",
        epilog=(
            "ImageNet validation images are split into 40,000 train, 4,991 dev and 5,000 test images. "
            "Example: python -B run.py eval --target-layers 6")
    )
    sub = cli.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--assets", type=Path, default=ROOT, help="Hugging Face download directory")
    common.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--batch-size", type=positive, default=BATCH_SIZE)
    common.add_argument("--workers", type=int, default=0)
    common.add_argument("--limit", type=positive, help="Use a prefix of each active split")

    fit = sub.add_parser("train", parents=[common])
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--target-layers", type=int, choices=PLANS, required=True)
    fit.add_argument("--epochs", type=positive, default=Plan.epochs, help="Training epochs (default: %(default)s)")
    fit.add_argument("--seed", type=int)

    scoring = argparse.ArgumentParser(add_help=False, parents=[common])
    scoring.add_argument("--split", choices=("dev", "test"), default="test")
    source = sub.add_parser("eval", parents=[scoring]).add_mutually_exclusive_group(required=True)
    source.add_argument("--target-layers", type=int, choices=PLANS, help="Use the supplied trained policy")
    source.add_argument("--checkpoint", type=Path, help="Use best.pt from train")
    sub.add_parser("full", parents=[scoring])

    args = cli.parse_args()
    if args.workers < 0:
        cli.error("--workers must be nonnegative")
    args.device = torch.device(args.device)
    return args


def main():
    args = parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    base = Encoder(args.assets, args.device)
    if args.mode == "train":
        train(base, args)
    else:
        evaluate(base, args)


if __name__ == "__main__":
    main()

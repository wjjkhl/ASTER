import argparse
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from aster import ASTER, Recipe, candidates
from backbone import BATCH_SIZE, SKIP, Encoder
from prepare import NAME, ROOT, TASK, write_file


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_paths(path, depth, minimum):
    lengths = path.ge(0).sum(1)
    assert (lengths >= minimum).all() and path[:, 0].eq(0).all()
    assert path.gather(1, (lengths - 1)[:, None]).eq(depth - 1).all()
    assert ((path[:, 1:] < 0) | (path[:, 1:] > path[:, :-1])).all()


def check(base, root, device):
    L = base.depth
    for bound in ("paper", "feasible"):
        for m in range(1, L + 1):
            def lengths(i, k):
                if i == L - 1:
                    yield k
                else:
                    for j in candidates(L, i, k, m, bound) or [i + 1]:
                        assert i < j < L
                        yield from lengths(j, k + 1)
            possible = set(lengths(0, 1))
            floor = max(2, min(L, m + int(bound == "paper")))
            assert possible == set(range(floor, L + 1)), (m, bound, possible)
    sample = base.dataset(root, "train", limit=4)
    x, valid, y = (t.to(device) for t in sample.tensors)
    cfg = Recipe(L, "paper", SKIP, 1.5, .001)
    net = ASTER(base.dim, L, cfg).to(device).eval()
    with torch.no_grad():
        expected = base.native(x, valid)
        result, path = net(base, x, valid)
        validate_paths(path, L, L)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=2e-5)
        err = float((result - expected).abs().max())
        net.cfg = replace(cfg, min_layers=2)
        batch_z, batch_p = net(base, x, valid)
        validate_paths(batch_p, L, 2)
        for i in range(len(x)):
            single_z, single_p = net(base, x[i:i+1], valid[i:i+1])
            torch.testing.assert_close(single_p[0], batch_p[i])
            torch.testing.assert_close(single_z[0], batch_z[i], atol=1e-4, rtol=1e-4)
    assert cfg.temperature(1) < cfg.temperature(0)
    seed_all(123)
    _, path, loss, _ = net.train()(base, x, valid, y)
    validate_paths(path, L, 2)
    assert torch.isfinite(loss)
    loss.backward()
    for part in (net.scorer, net.adapter):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0
    assert all(p.grad is None for p in base.model.parameters())
    print(json.dumps(dict(model=NAME, examples=len(x), depth=L, full_max_abs_error=err,
                          train_paths=path.tolist(), checks="passed")))


def batches(base, args, role):
    data = base.dataset(args.assets, role, args.limit)
    return DataLoader(data, batch_size=args.batch_size, shuffle=role == "train",
                      num_workers=args.workers, pin_memory=torch.device(args.device).type == "cuda")


@torch.inference_mode()
def measure(base, net, loader, device):
    L = base.depth
    count = correct = total = 0
    hist = [0] * (L + 1)
    for batch in loader:
        x, valid, y = (t.to(device) for t in batch)
        if net is None:
            logits = base.native(x, valid)
            path = torch.arange(L).expand(len(y), L)
        else:
            logits, path = net(base, x, valid)
            validate_paths(path, L, net.cfg.min_layers)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite evaluation logits")
        pred = logits.argmax(1)
        correct += int(pred.eq(y).sum())
        lengths = path.ge(0).sum(1).tolist()
        total += sum(lengths)
        for n in lengths:
            hist[n] += 1
        count += len(y)
    if not count:
        raise ValueError("Empty evaluation split")
    return dict(examples=count, correct=correct, accuracy_pct=100*correct/count,
                avg_executed=total/count, theoretical_speedup=L*count/total,
                counts_by_depth=hist)


def train_epoch(base, net, opt, loader, args, epoch, updates):
    opt.zero_grad(set_to_none=True)
    window = 0
    stats = torch.zeros(7, device=args.device, dtype=torch.float64)
    for step, batch in enumerate(loader, 1):
        x, valid, y = (t.to(args.device) for t in batch)
        logits, path, loss, parts = net(base, x, valid, y, updates=updates)
        size = len(y)
        (loss * size).backward()
        window += size
        stats[:3] += parts * size
        stats[3] += loss.detach() * size
        stats[4] += logits.detach().argmax(1).eq(y).sum()
        stats[5] += path.ge(0).sum()
        stats[6] += size
        if step % args.accumulate and step != len(loader):
            continue

        for p in net.parameters():
            if p.grad is not None:
                p.grad.div_(window)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        updates += 1
        window = 0
        if updates % 50 == 0 or step == len(loader):
            ce, rl, kd, total, ok, layers, n = stats.tolist()
            record = dict(epoch=epoch, batch=step, updates=updates, samples=int(n),
                          tau=net.cfg.temperature(updates - 1), ce=ce/n, rl=rl/n, kd=kd/n,
                          loss=total/n, train_acc=ok/n, avg_layers=layers/n)
            print(json.dumps(record), flush=True)
    return updates


def train(base, args):
    floor = min(base.depth, args.min_layers + int(args.bound == "paper"))
    if floor >= base.depth:
        raise ValueError("This minimum permits only full depth. Use full or lower the minimum.")
    loader = batches(base, args, "train")
    steps_per_epoch = math.ceil(len(loader) / args.accumulate)
    n_updates = steps_per_epoch * args.epochs
    alpha = math.log(10) / max(1, n_updates - 1) if args.alpha is None else args.alpha
    cfg = Recipe(args.min_layers, args.bound, args.skip, args.tau0, alpha,
                 task=args.task, efficiency=args.efficiency, gamma=args.gamma,
                 ce=args.ce, rl=args.rl, kd=args.kd, cls=args.cls, token=args.token,
                 kd_temp=args.kd_temp)
    cfg.temperature(n_updates - 1)
    net = ASTER(base.dim, base.depth, cfg).to(args.device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    args.out.mkdir(parents=True)
    updates = 0
    for epoch in range(1, args.epochs + 1):
        seed_all(args.seed + epoch - 1)
        updates = train_epoch(base, net, opt, loader, args, epoch, updates)
    with write_file(args.out / "best.pt") as out:
        torch.save(dict(min_layers=cfg.min_layers, bound=cfg.bound, policy=net.state_dict()), out)


@torch.inference_mode()
def evaluate(base, args):
    net = None
    if args.mode == "eval":
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = Recipe(saved["min_layers"], saved["bound"], SKIP, 1.5, .001)
        net = ASTER(base.dim, base.depth, cfg).to(args.device).eval()
        net.load_state_dict(saved["policy"])
    loader = batches(base, args, "validation")
    metrics = measure(base, net, loader, args.device)
    print(json.dumps(dict(model=NAME, mode=args.mode, dataset=TASK, split="validation", **metrics)))


def positive(s):
    value = int(s)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main():
    cli = argparse.ArgumentParser(description="Train or evaluate ASTER on SST-2")
    sub = cli.add_subparsers(dest="mode", required=True)
    for mode in ("check", "train", "eval", "full"):
        p = sub.add_parser(mode, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument("--assets", type=Path, default=ROOT, help="Hugging Face download directory")
        p.add_argument("--device", default="cpu" if mode == "check" or not torch.cuda.is_available() else "cuda")
        p.add_argument("--seed", type=int, default=42)
        if mode == "check":
            continue
        p.add_argument("--batch-size", type=positive, default=BATCH_SIZE)
        p.add_argument("--limit", type=positive, help="Use only the first N examples of the active split")
        p.add_argument("--workers", type=int, default=0)
        if mode == "eval":
            p.add_argument("--checkpoint", type=Path, required=True)
        if mode == "train":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--min-layers", type=positive, required=True)
            p.add_argument("--bound", choices=("paper", "feasible"), default="paper")
            p.add_argument("--epochs", type=positive, default=3)
            p.add_argument("--accumulate", type=positive, default=4)
            p.add_argument("--lr", type=float, default=5e-5)
            p.add_argument("--tau0", type=float, default=1.5)
            p.add_argument("--alpha", type=float, help="Eq. 9. Default decays tau by 10x over training")
            for field, default in dict(task=1., efficiency=.01, skip=SKIP, gamma=.99, ce=10.,
                                       rl=.5, kd=1., cls=1., token=1., kd_temp=1.).items():
                p.add_argument("--" + field.replace("_", "-"), type=float, default=default)
    args = cli.parse_args()
    seed_all(args.seed)
    base = Encoder(args.assets, args.device)
    if args.mode == "check":
        check(base, args.assets, args.device)
    elif args.mode == "train":
        train(base, args)
    else:
        evaluate(base, args)


if __name__ == "__main__":
    main()

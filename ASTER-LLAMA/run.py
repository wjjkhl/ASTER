import argparse
import json
import math
import os
import random
from collections import Counter
from itertools import cycle
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from aster import ASTER, Recipe, calibrate
from backbone import ROPE, Decoder, batches, collate
from prepare import NAME, TASK, add_inputs, write_file

BATCH_SIZE = 4
CALIBRATION_BATCHES = 24
DRAWS_PER_PASS = 2
SUBSET_SEED = 43


def report(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def train_epoch(base, net, opt, groups, draws, offset):
    net.train()
    for step, group in enumerate(groups, offset + 1):
        ids, last = collate(group, base.device)
        labels = torch.tensor([row.answer for row in group], dtype=torch.long, device=base.device)
        opt.zero_grad(set_to_none=True)
        teacher = base.teacher(ids, last)
        parts = torch.zeros(3, device=base.device)
        for start in range(0, draws, DRAWS_PER_PASS):
            count = min(DRAWS_PER_PASS, draws - start)
            _, _, loss, terms = net(base, ids, last, labels, step - 1, teacher=teacher, draws=count)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            weight = count / draws
            (loss * weight).backward()
            parts.add_(terms, alpha=weight)
        del teacher
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 32 == 0 or step == offset + len(groups):
            ce, rl, kd = parts.tolist()
            report(min_layers=net.cfg.min_layers, step=step, ce=ce, rl=rl, kd=kd)


def checked_policy(state):
    if not all(t.isfinite().all() for t in state.values()):
        raise FloatingPointError("Non-finite ASTER parameters")
    return state


def train(base, args):
    rows = base.dataset(args.assets, "train")
    seed = args.data_order_seed
    epochs = args.epochs or 1
    available = math.ceil(len(rows) / args.batch_size)
    steps = available if args.epochs else args.steps
    if steps > available:
        raise ValueError("Use --epochs for multiple passes through the training data")

    samples = batches(rows, BATCH_SIZE, random.Random(seed))[:CALIBRATION_BATCHES]
    stats = calibrate(base, (collate(g, base.device) for g in samples), args.preset)
    validation = base.dataset(args.assets, "validation") if args.validate else None
    args.out.mkdir(parents=True)
    for minimum, (start, end) in args.temperatures.items():
        training = dict(preset=args.preset, draws=args.draws, calibration_examples=sum(map(len, samples)),
                        epochs=epochs, steps_per_epoch=steps, seed=args.seed, data_order_seed=seed,
                        batch_size=args.batch_size, lr=args.lr, policy_lr=args.policy_lr, cog_lr=args.cog_lr,
                        tau_start=start, tau_end=end)
        report(min_layers=minimum, **training)
        torch.manual_seed(args.seed)
        alpha = math.log(start / end) / max(1, epochs * steps - 1)
        net = ASTER(base, Recipe(minimum, start, alpha))
        net.initialize(*stats)
        net.to(base.device)
        opt = torch.optim.AdamW([
            dict(params=net.adapter.parameters(), lr=args.lr),
            dict(params=[net.cog], lr=args.cog_lr),
            dict(params=net.scorer.parameters(), lr=args.policy_lr),
        ], weight_decay=0.)
        for epoch in range(1, epochs + 1):
            groups = batches(rows, args.batch_size, random.Random(seed + epoch - 1))[:steps]
            train_epoch(base, net, opt, groups, args.draws, (epoch - 1) * steps)
            folder = args.out if epochs == 1 else args.out / f"epoch-{epoch}"
            path = folder / f"aster-{minimum}.pt"
            progress = dict(epoch=epoch, updates=epoch * steps, train_examples=sum(map(len, groups)))
            policy = checked_policy({k: v.cpu() for k, v in net.state_dict().items()})
            with write_file(path) as out:
                torch.save(dict(min_layers=minimum, protocol=base.protocol,
                                training=training | progress, policy=policy), out)
            report(checkpoint=str(path), min_layers=minimum, **progress)
            if validation is not None:
                evaluate(base, net, validation, None, path, epoch=epoch)


def metrics(margin, label, paths, depth):
    n = len(label)
    if not n or len(margin) != n or paths.total() != n:
        raise ValueError("Incomplete evaluation")
    if not margin.isfinite().all():
        raise FloatingPointError("Non-finite evaluation logits")
    predicted = margin > 0
    positives = int(label.sum())
    negatives = n - positives
    tp, tn = int((predicted & label).sum()), int((~predicted & ~label).sum())
    yes = tp / positives if positives else None
    no = tn / negatives if negatives else None
    auroc = None
    if positives and negatives:
        neg, pos = margin[~label].sort().values, margin[label]
        ranks = torch.searchsorted(neg, pos) + torch.searchsorted(neg, pos, right=True)
        auroc = int(ranks.sum()) / (2 * positives * negatives)
    mode, count = paths.most_common(1)[0]
    hist = Counter(map(len, paths.elements()))
    total = sum(length * freq for length, freq in hist.items())
    return dict(examples=n, correct=tp + tn, accuracy_pct=100 * (tp + tn) / n,
                true_yes=positives, predicted_yes=tp + negatives - tn, tp=tp, tn=tn,
                yes_recall=yes, no_recall=no, auroc=auroc,
                balanced_accuracy=(yes + no) / 2 if positives and negatives else None,
                total_blocks=total, avg_executed=total / n, theoretical_speedup=depth * n / total, counts_by_depth=hist,
                unique_paths=len(paths), most_common_path=mode, most_common_count=count, mode_share=count / n)


@torch.inference_mode()
def evaluate(base, net, rows, size, path, **metadata):
    groups = batches(rows, size)
    scores, labels, paths = [], [], Counter()
    if net is not None:
        net.eval()
    for group in groups:
        ids, last = collate(group, base.device)
        if net is None:
            logits = base.native(ids, last)
            paths[tuple(range(base.depth))] += len(group)
        else:
            logits, routes = net(base, ids, last)
            paths.update(map(tuple, routes))
        scores.append(logits[:, 1] - logits[:, 0])
        labels.extend(row.answer for row in group)
    if not labels or len(labels) != len(rows):
        raise ValueError("Missing validation predictions")
    stats = metrics(torch.cat(scores).cpu(), torch.tensor(labels), paths, base.depth)
    report(model=NAME, dataset=TASK, split="validation", mode="full" if net is None else "eval",
           min_layers=base.depth if net is None else net.cfg.min_layers, checkpoint=str(path) if path else None,
           batch_size=size, batches=len(groups), batching="table1/llama" if size is None else "fixed",
           model_dir=str(base.folder), bos=base.tokenizer.bos_token_id, rope=ROPE, **metadata, **base.protocol, **stats)


def load_policy(base, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["protocol"] != base.protocol:
        raise ValueError(f"BoolQ prompt or answer scoring mismatch in {path}")
    net = ASTER(base, Recipe(saved["min_layers"]))
    net.load_state_dict(checked_policy(saved["policy"]))
    return net.to(base.device)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def temperatures(args, cli):
    starts = args.tau_start or [None]
    if len(starts) not in (1, len(args.min_layers)):
        cli.error("Provide one --tau-start or one per minimum depth")
    plan = {}
    fp32 = torch.finfo(torch.float32)
    for m, start in zip(args.min_layers, cycle(starts)):
        if m in plan or not 2 <= m < Decoder.depth:
            cli.error("Choose distinct minimum depths from 2 to 31")
        cold = m not in (24, 28) if args.preset == "multisample" else m == 16
        initial, final = (.04, .01) if cold else (Recipe.tau0, .06)
        start = initial if start is None else start
        end = final if args.tau_end is None else args.tau_end
        if not fp32.tiny <= end <= start <= fp32.max:
            cli.error(f"Expected finite 0 < tau_end <= tau_start at depth {m}")
        plan[m] = start, end
    return plan


def parse_args():
    cli = argparse.ArgumentParser(description="Train or evaluate ASTER on BoolQ with Llama 3.1-8B.")
    sub = cli.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    add_inputs(common)
    common.add_argument("--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu")

    fit = sub.add_parser("train", parents=[common], help="Fit one policy per depth on BoolQ train")
    fit.add_argument("--out", type=Path, required=True, help="New checkpoint directory")
    fit.add_argument("--min-layers", type=int, nargs="+", default=[28, 24, 16], help="Minimum including the final block")
    fit.add_argument("--batch-size", type=positive, default=BATCH_SIZE, help="Questions per update")
    duration = fit.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=positive, default=256, help="Updates per depth (default 256)")
    duration.add_argument("--epochs", type=positive, help="Complete shuffled epochs per depth")
    fit.add_argument("--validate", action="store_true", help="Report every epoch without selecting a winner")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--data-order-seed", type=int, help="Shuffle seed, defaults to --seed")
    fit.add_argument("--preset", choices=("base", "multisample", "random"), default="base",
                     help="Cosine prior, paired prior, or random scorer. All calibrate the adapter on train.")
    fit.add_argument("--draws", type=positive, help="Training paths per question (multisample 4, otherwise 1)")
    fit.add_argument("--tau-start", type=float, nargs="+", help="One initial temperature or one per depth")
    fit.add_argument("--tau-end", type=float, help="Final temperature for all depths")
    for name, rate in (("lr", 2e-5), ("policy-lr", 2e-5), ("cog-lr", 2e-6)):
        fit.add_argument("--" + name, type=float, default=rate, help="Learning rate (default %(default)s)")

    scoring = argparse.ArgumentParser(add_help=False, parents=[common])
    scoring.add_argument("--batch-size", type=positive, nargs="+", default=[None],
                         help="Override table1/llama batching. Score each fixed size separately.")
    scoring.add_argument("--limit", type=positive, help=f"Sample N validation questions with seed {SUBSET_SEED}")
    ev = sub.add_parser("eval", parents=[scoring], help="Evaluate one greedy path per question")
    ev.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    sub.add_parser("full", parents=[scoring], help="Evaluate all 32 blocks").set_defaults(checkpoint=[None])

    args = cli.parse_args()
    if args.mode == "train":
        if args.out.exists():
            cli.error("Output directory already exists")
        if args.data_order_seed is None:
            args.data_order_seed = args.seed
        if min(args.seed, args.data_order_seed) < 0:
            cli.error("Seeds must be nonnegative")
        if not all(0 < lr < math.inf for lr in (args.lr, args.policy_lr, args.cog_lr)):
            cli.error("Learning rates must be positive and finite")
        args.draws = args.draws or (4 if args.preset == "multisample" else 1)
        args.temperatures = temperatures(args, cli)
    elif len(set(args.batch_size)) != len(args.batch_size):
        cli.error("Duplicate batch size")
    elif args.mode == "eval" and not all(path.is_file() for path in args.checkpoint):
        cli.error("Each --checkpoint must be an existing policy file")
    return args


def main():
    args = parse_args()
    torch.use_deterministic_algorithms(True)
    if args.device.type == "cuda" and args.device.index is not None:
        torch.cuda.set_device(args.device)
    base = Decoder(args.assets, args.device, args.model_dir)
    if args.mode == "train":
        return train(base, args)

    rows = base.dataset(args.assets, "validation")
    if args.limit is not None:
        indices = random.Random(SUBSET_SEED).sample(range(len(rows)), args.limit)
        rows = [rows[i] for i in sorted(indices)]
    for path in args.checkpoint:
        net = load_policy(base, path) if path else None
        for size in args.batch_size:
            evaluate(base, net, rows, size, path, subset_seed=SUBSET_SEED if args.limit else None)


if __name__ == "__main__":
    main()

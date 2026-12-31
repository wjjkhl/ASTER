import math
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from components import DynamicAdapter, ScoringModel
from reward import policy_loss


@dataclass(frozen=True)
class Recipe:
    min_layers: int
    tau0: float = .12
    alpha: float = 0.
    task: float = 32.
    efficiency: float = .01
    skip: float = .1
    gamma: float = .99

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in vars(self).values()) or self.gamma > 1 or not self.tau0:
            raise ValueError("Invalid reward or temperature settings")

    def temperature(self, step):
        tau = self.tau0 * math.exp(-self.alpha * step)
        if not torch.finfo(torch.float32).tiny <= tau < math.inf:
            raise ValueError("Invalid sampling temperature")
        return tau


@torch.no_grad()
def calibrate(base, batches, preset):
    observations, outputs = [], []
    for ids, last in batches:
        states = list(base.cognitive_states(ids, last))
        stats = [torch.stack((F.cosine_similarity(x, y), x.std(-1, unbiased=False)), dim=-1)
                 for x, y in pairwise(states)]
        observations.append(torch.stack(stats))
        if preset == "multisample":
            outputs.append(torch.stack(states[1:]).cpu())

    values = torch.cat(observations, dim=1).cpu()
    if not values.isfinite().all():
        raise FloatingPointError("Non-finite calibration statistics")
    centers = None
    if outputs:
        order = outputs[::3] + outputs[1::3] + outputs[2::3]
        centers = torch.cat(order, dim=1)[:, :32].mean(1)
    similarity = None if preset == "random" else values[..., 0].mean(1)
    return similarity, values[..., 1], centers


def distillation(h, target, questions):
    ref, weights = target
    mse = (h.float() - ref[questions].float()).square().mean(-1)
    return (weights[questions] * mse).sum(-1)


class ASTER(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        if type(cfg.min_layers) is not int or not 2 <= cfg.min_layers <= base.depth:
            raise ValueError("Invalid execution depth")
        self.cfg = cfg
        self.depth = base.depth
        self.scorer = ScoringModel(base.dim, base.depth)
        self.adapter = DynamicAdapter(base.dim, base.depth)
        self.cog = nn.Parameter(base.initial_cog.detach().float().clone())

    @torch.no_grad()
    def initialize(self, similarity, scales, centers):
        if similarity is None:
            gain = scales.median()
        else:
            ranked = similarity[1:-1].argsort(descending=True) + 1
            budget = self.depth - self.cfg.min_layers
            if budget <= 0:
                raise ValueError("A calibrated policy must allow skips")
            threshold = similarity[ranked[min(budget, len(ranked) - 1)]]
            self.scorer.initialize_prior(similarity, threshold, centers)
            gain = scales.median(1).values[ranked[:budget]].median()
        if not 0 < gain < math.inf:
            raise ValueError("Expected a positive adapter gain")
        self.adapter.norm.weight.fill_(gain.item())

    def select(self, cog, source, executed, tau):
        limits = [min(self.depth - 1, self.depth - self.cfg.min_layers + k) for k in executed]
        first, final = source + 1, max(limits)
        if first == final:
            return limits, cog.new_zeros(len(cog), dtype=torch.float32)
        targets = torch.arange(first, final + 1, device=cog.device)
        invalid = targets > targets.new_tensor(limits)[:, None]
        scores = self.scorer(cog, source, targets, invalid)
        if not self.training:
            return (first + scores.argmax(-1)).tolist(), None
        logp = (scores / tau).masked_fill(invalid, -torch.inf).log_softmax(-1)
        action = torch.multinomial(logp.detach().exp(), 1)
        return (first + action[:, 0]).tolist(), logp.gather(1, action)[:, 0]

    def forward(self, base, ids, last, labels=None, updates=0, *, teacher=None, draws=1):
        if self.training and (labels is None or teacher is None or len(teacher) != self.depth):
            raise ValueError("Training requires labels and teacher targets")
        if type(draws) is not int or draws < 1 or (not self.training and draws != 1):
            raise ValueError("Use at least one training draw and exactly one evaluation path")

        cfg, depth = self.cfg, self.depth
        if draws > 1:
            ids, last, labels = (x.repeat_interleave(draws, dim=0) for x in (ids, last, labels))
        n = len(ids)
        rows = torch.arange(n, device=ids.device)
        state, rope = base.embed(ids)
        state[rows, last] = self.cog.to(state.dtype)
        paths = [[0] for _ in range(n)]
        tau = cfg.temperature(updates) if self.training else None
        if self.training:
            question_ids = rows // draws if draws > 1 else None
            log_probs = [[] for _ in paths]
            kd = torch.zeros(n, device=ids.device)

        for i in range(depth):
            active = [b for b, path in enumerate(paths) if path[-1] == i]
            if not active:
                continue
            full = len(active) == n
            idx = slice(None) if full else rows.new_tensor(active)
            h = base.block(i, state if full else state[idx], rope)
            if self.training:
                questions = idx if draws == 1 else question_ids[idx]
                loss = distillation(h, teacher[i], questions)
                kd = kd + loss if full else kd.index_add(0, idx, loss)
            if i == depth - 1:
                break

            cog = h[rows[:len(active)], last[idx]]
            executed = [len(paths[b]) for b in active]
            targets, chosen = self.select(cog, i, executed, tau)
            h = self.adapter(h, i, targets)
            state = h if full else state.index_copy(0, idx, h)
            for r, b in enumerate(active):
                paths[b].append(targets[r])
                if self.training:
                    log_probs[b].append(chosen[r])

        for path in paths:
            if len(path) < cfg.min_layers or path[-1] != depth - 1 or any(i >= j for i, j in pairwise(path)):
                raise ValueError(f"Invalid route {path}")
        logits = base.head(h[rows, last])
        if not self.training:
            return logits, paths
        ce = F.cross_entropy(logits, labels)
        rl = policy_loss(log_probs, paths, logits.argmax(1).eq(labels), depth, cfg)
        kd = (kd / kd.new_tensor([len(path) for path in paths])).mean()
        return logits, paths, ce + rl + kd, torch.stack((ce, rl, kd)).detach()

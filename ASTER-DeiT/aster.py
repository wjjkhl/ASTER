import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from components import DynamicAdapter, ScoringModel
from reward import distance_reward, policy_loss


@dataclass(frozen=True)
class Recipe:
    layers: int
    skip: float
    tau0: float
    kd: float
    token: float
    kd_temp: float
    alpha: float = 0.
    task: float = 1.
    efficiency: float = 4.
    gamma: float = .04
    cls: float = 1.
    rl: float = .5

    def __post_init__(self):
        if not all(math.isfinite(x) and x >= 0 for x in vars(self).values()):
            raise ValueError("Recipe values must be finite and nonnegative")
        if self.gamma > 1 or min(self.kd_temp, self.tau0) <= 0:
            raise ValueError("Invalid discount or temperature")

    def temperature(self, updates):
        return max(self.tau0 / 4, self.tau0 * math.exp(-self.alpha * updates))


def candidates(depth, source, executed, layers):
    target = torch.arange(source + 1, depth, device=executed.device)
    stop = depth - (layers - 1 - executed).clamp_min(0)
    return target < stop[:, None]


def action_distribution(scores, legal, temperature):
    centered = scores - scores.amax(-1, keepdim=True)
    logits = (centered / temperature).masked_fill(~legal, -torch.inf)
    return Categorical(logits=logits, validate_args=False)


def distillation(student, teacher, cfg):
    def importance(h):
        dots = torch.bmm(h[:, 1:], h[:, 0, :, None]).squeeze(-1)
        return (dots / cfg.kd_temp).sigmoid()

    mse = (student - teacher).square().mean(-1)
    weight = importance(student) * importance(teacher)
    return cfg.cls * mse[:, 0] + cfg.token * (weight * mse[:, 1:]).sum(1)


class ASTER(nn.Module):
    def __init__(self, dim, depth, cfg):
        super().__init__()
        if not 2 <= cfg.layers <= depth:
            raise ValueError("Invalid execution budget")
        self.scorer = ScoringModel(dim, depth)
        self.adapter = DynamicAdapter(dim, depth)
        self.cfg = cfg

    def adapt(self, h, source, target):
        jumps = (target > source + 1).nonzero(as_tuple=True)[0]
        if not len(jumps):
            return h
        if len(jumps) == len(h):
            return self.adapter(h, source, target.to(h.device, non_blocking=True))
        dest = target[jumps].to(h.device, non_blocking=True)
        rows = jumps.to(h.device, non_blocking=True)
        return h.index_copy(0, rows, self.adapter(h.index_select(0, rows), source, dest))

    def forward(self, base, x, labels=None, updates=0):
        if self.training and labels is None:
            raise ValueError("Training requires labels")
        cfg, depth = self.cfg, base.depth
        n, device = len(x), x.device
        with torch.no_grad():
            state = base.block(0, base.embed(x, self.training), self.training)
            if self.training:
                teacher = [state]
                for i in range(1, depth):
                    teacher.append(base.block(i, teacher[-1], True))
                tau = cfg.temperature(updates)
                distance = torch.arange(1, depth, dtype=torch.float32, device=device)
                rewards = distance_reward(distance, depth, cfg)
                logp = state.new_zeros(n, depth - 1)
                expected = torch.zeros_like(logp)
                matches = []

        path = torch.full((n, depth), -1, dtype=torch.long, device="cpu")
        current, count = path.new_zeros(n), path.new_zeros(n)
        for i in range(depth):
            active = (current == i).nonzero(as_tuple=True)[0]
            if not len(active):
                continue
            step = count[active]
            path[active, step] = i
            count[active] += 1
            rows = active.to(device, non_blocking=True)
            full = len(active) == n
            h = state if full else state.index_select(0, rows)
            if i:
                h = base.block(i, h, self.training)
            if self.training:
                ref = teacher[i] if full else teacher[i].index_select(0, rows)
                matches.append((h, ref))
            if i == depth - 1:
                break

            step = step.to(device, non_blocking=True)
            legal = candidates(depth, i, step + 1, cfg.layers)
            scores = self.scorer(h[:, 0].detach(), i, legal)
            if self.training:
                dist = action_distribution(scores, legal, tau)
                action = dist.sample()
                logp[rows, step] = dist.log_prob(action)
                expected[rows, step] = dist.probs @ rewards[:scores.size(1)]
            else:
                action = scores.argmax(1)
            target = (i + 1 + action).cpu()
            current[active] = target
            h = self.adapt(h, i, target)
            state = h if full else state.index_copy(0, rows, h)

        logits = base.classify(h)
        path = path.to(device, non_blocking=True)
        if not self.training:
            return logits, path
        ce = F.cross_entropy(logits, labels)
        rl = policy_loss(logp, expected, path, logits.detach().argmax(1).eq(labels), cfg)
        kd = torch.stack([distillation(s, t, cfg).sum() for s, t in matches]).sum() / n
        total = ce + cfg.rl * rl + cfg.kd * kd
        return logits, path, total, torch.stack((ce, rl, kd)).detach()

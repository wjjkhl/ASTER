import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from components import DynamicAdapter, ScoringModel
from reward import TIDR_V2


@dataclass(frozen=True)
class Recipe:
    min_layers: int
    bound: str
    skip: float
    tau0: float
    alpha: float
    task: float = 1.
    efficiency: float = .01
    gamma: float = .99
    ce: float = 10.
    rl: float = .5
    kd: float = 1.
    cls: float = 1.
    token: float = 1.
    kd_temp: float = 1.

    def temperature(self, updates):
        tau = self.tau0 * math.exp(-self.alpha * updates)
        if not math.isfinite(tau) or tau <= torch.finfo(torch.float32).tiny:
            raise ValueError("Invalid temperature. Check --tau0, --alpha and total updates.")
        return tau


def candidates(depth, current, k, minimum, bound):
    required = max(0, minimum - k)
    stop = depth - required
    if bound == "feasible":
        stop = min(depth, stop + 1)
    elif bound != "paper":
        raise ValueError(bound)
    return list(range(current + 1, stop))


def distillation(student, teacher, valid, cfg):
    def importance(h):
        return torch.sigmoid(torch.bmm(h[:, 1:], h[:, 0, :, None]).squeeze(-1) / cfg.kd_temp)
    mse = F.mse_loss(student, teacher, reduction="none").mean(-1)
    weights = importance(teacher) * importance(student)
    tokens = (weights * mse[:, 1:]).masked_fill(~valid[:, 1:], 0).sum(1)
    return cfg.cls * mse[:, 0] + cfg.token * tokens


class ASTER(nn.Module):
    def __init__(self, dim, depth, cfg):
        super().__init__()
        if not 1 <= cfg.min_layers <= depth or depth < 2:
            raise ValueError("Invalid minimum/depth")
        if cfg.kd_temp <= 0 or cfg.alpha <= 0 or cfg.tau0 <= 0 or not 0 <= cfg.gamma <= 1:
            raise ValueError("Require positive temperatures, alpha > 0 and 0 <= gamma <= 1")
        self.scorer = ScoringModel(dim, 256, depth, torch.float32)
        self.adapter = DynamicAdapter(dim, 128, depth, torch.float32)
        self.reward = TIDR_V2(cfg.task, cfg.efficiency, depth, cfg.skip)
        self.cfg = cfg
        self.depth = depth

    def forward(self, base, x, valid, labels=None, updates=0):
        cfg, L = self.cfg, self.depth
        batch = x.size(0)
        if self.training and labels is None:
            raise ValueError("Training requires labels")
        with torch.no_grad():
            state, mask = base.embed(x, valid)
            teacher = [state]
            if self.training:
                for i in range(L):
                    teacher.append(base.block(i, teacher[-1], mask))

        if self.training:
            tau = cfg.temperature(updates)
        path = x.new_full((batch, L), -1, dtype=torch.long)
        current = path.new_zeros(batch)
        kd = state.new_zeros(batch)
        log_probs = []
        for k in range(1, L + 1):
            active_layers = current[current < L].unique().tolist()
            if not active_layers:
                break
            next_layer = torch.full_like(current, L)
            next_state = state.clone()
            step_logp = state.new_zeros(batch)
            for i in active_layers:
                rows = (current == i).nonzero(as_tuple=True)[0]
                path[rows, k - 1] = i
                submask = None if mask is None else mask.index_select(0, rows)
                h = base.block(i, state.index_select(0, rows), submask)
                if self.training:
                    loss = distillation(h, teacher[i + 1][rows], valid[rows], cfg)
                    kd = kd.index_add(0, rows, loss)

                if i != L - 1:
                    choices = candidates(L, i, k, cfg.min_layers, cfg.bound)
                    if choices:
                        raw = self.scorer(h[:, 0], i, choices)
                        scores = F.softmax(raw.float(), dim=-1)
                        if self.training:
                            dist = Categorical(logits=scores / tau)
                            actions = dist.sample()
                            step_logp = step_logp.index_copy(0, rows, dist.log_prob(actions))
                        else:
                            actions = scores.argmax(-1)
                        target = current.new_tensor(choices)[actions]
                        adapted = h.clone()
                        for j in target[target > i + 1].unique().tolist():
                            subset = (target == j).nonzero(as_tuple=True)[0]
                            changed = self.adapter(h.index_select(0, subset), i, j)
                            adapted.index_copy_(0, subset, changed)
                        h = adapted
                    else:
                        target = torch.full_like(rows, i + 1)
                    next_layer[rows] = target
                next_state.index_copy_(0, rows, h)
            state, current = next_state, next_layer
            if self.training and k < L:
                log_probs.append(step_logp)

        logits = base.head(state)
        if not self.training:
            return logits, path
        ce = F.cross_entropy(logits, labels)
        returns = self.reward.returns(path, logits.detach().argmax(1).eq(labels), cfg.gamma)
        logp = torch.stack(log_probs)
        rl = -(logp * returns[:len(logp)]).sum(0).mean()
        kd = kd.mean()
        total = cfg.ce * ce + cfg.rl * rl + cfg.kd * kd
        return logits, path, total, torch.stack((ce, rl, kd)).detach()

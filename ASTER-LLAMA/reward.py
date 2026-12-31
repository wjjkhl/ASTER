import math

import torch


def returns(path, correct, depth, cfg):
    steps = len(path) - 1
    gains = [0.] * steps
    future = 0.
    for t in reversed(range(steps)):
        distance = path[t + 1] - path[t]
        fraction = distance / depth
        reward = cfg.efficiency * math.log1p(distance) - cfg.skip * fraction ** 2
        if t == steps - 1:
            omega = (1 / steps) / (1 + math.exp(-fraction))
            reward += cfg.task * omega * (1 if correct else -1)
        future = reward + cfg.gamma * future
        gains[t] = future
    return gains


def policy_loss(log_probs, paths, correct, depth, cfg):
    gains = [g for p, c in zip(paths, correct.tolist(), strict=True) for g in returns(p, c, depth, cfg)]
    logp = torch.stack([x for row in log_probs for x in row])
    return -torch.dot(logp, logp.new_tensor(gains)) / len(paths)

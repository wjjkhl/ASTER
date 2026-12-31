import torch


def distance_reward(distance, depth, cfg):
    return cfg.efficiency * distance.log1p() - cfg.skip * (distance / depth).square()


@torch.no_grad()
def returns(path, correct, cfg):
    depth = path.size(1)
    steps = path.ge(0).sum(1, keepdim=True) - 1
    time = torch.arange(depth - 1, device=path.device)
    distance = path.diff().clamp_min(0).float()
    immediate = distance_reward(distance, depth, cfg)
    omega = (steps - time) / steps * (distance / depth).sigmoid()
    terminal = (2 * correct[:, None].float() - 1) * (time == steps - 1)
    gains = immediate + cfg.task * omega * terminal
    gains.masked_fill_(time >= steps, 0)
    for j in range(depth - 3, -1, -1):
        gains[:, j] += cfg.gamma * gains[:, j + 1]
    return gains, immediate


def policy_loss(logp, expected, path, correct, cfg):
    active = path[:, 1:].ge(0)
    discounted, immediate = returns(path, correct, cfg)
    residual = discounted - immediate
    others = active.sum(0) - 1
    baseline = (residual.sum(0) - residual) / others.clamp_min(1)
    surrogate = -((logp * (residual - baseline) + expected) * active).sum(1).mean()
    sampled = -(logp.detach() * discounted * active).sum(1).mean()
    return sampled + (surrogate - surrogate.detach())

import math

import torch
from torch import nn
from torch.nn import functional as F


def jump_prior(similarity, threshold, paired):
    depth = len(similarity)
    values = (32 * (similarity - threshold)).clamp(-2.5, .30)
    prefix = F.pad(values.cumsum(0), (1, 0))
    i = torch.arange(depth, device=similarity.device)[:, None]
    j = i.T
    gap = (j - i - 1).clamp_min(0)
    prior = prefix[j] - prefix[i + 1] - .04 * gap * (gap - 1) / 2
    prior = prior.clamp(-3, 2).masked_fill(j <= i, 0) / math.sqrt(depth)
    if paired:
        best = prior.masked_fill(j <= i, -torch.inf).argmax(1)
        prior[(best > i[:, 0] + 1) & (best < depth - 1)] *= .125
    return prior


class ScoringModel(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        self.dim = dim
        width = 64
        self.position = nn.Embedding(depth, width)
        self.mlp = nn.Sequential(nn.Linear(dim + 2 * width, 256), nn.GELU(), nn.Linear(256, 1))

    @torch.no_grad()
    def initialize_prior(self, similarity, threshold, centers):
        depth, width = self.position.weight.shape
        scale = math.sqrt(depth)
        first, _, last = self.mlp
        content, source, target = first.weight.split((self.dim, width, width), dim=1)
        eye = torch.eye(depth, device=first.weight.device)
        self.position.weight[:, :depth] = scale * eye
        first.weight[:depth] = 0
        first.bias[:depth] = -10
        source[:depth, :depth] = 15 * eye / scale
        target[:depth, :depth] = jump_prior(similarity, threshold, centers is not None)
        last.weight[:, :depth] = 1
        last.bias.zero_()

        if centers is None:
            return
        pairs, remainder = divmod(first.out_features - depth, 2)
        if remainder or not pairs or centers.shape != (depth, self.dim) or not centers.isfinite().all():
            raise ValueError("Invalid channel count or calibration means")
        plus, minus = slice(depth, depth + pairs), slice(depth + pairs, None)
        content[plus].mul_(8)
        target[plus].mul_(4)
        first.weight[minus] = first.weight[plus]
        first.bias[minus] = first.bias[plus]
        content[minus].neg_()
        offset = (content[plus] @ centers.to(content).T) / scale
        source[plus, :depth].sub_(offset)
        source[minus, :depth].add_(offset)
        last.weight[:, minus] = -last.weight[:, plus]

    def forward(self, cog, source, targets, invalid):
        current = self.position.weight[source].expand(len(cog), -1)
        context = torch.cat((cog.float(), current), dim=1)
        next_pos = self.position(targets).expand(len(cog), -1, -1)
        inputs = torch.cat((context[:, None].expand(-1, len(targets), -1), next_pos), dim=2)
        return self.mlp(inputs).squeeze(-1).masked_fill(invalid, -torch.inf).softmax(-1)


class DynamicAdapter(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        self.position = nn.Embedding(depth, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, dim))
        self.norm = nn.LayerNorm(dim)
        nn.init.normal_(self.position.weight, std=.01)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h, source, targets):
        jumps = [(row, j) for row, j in enumerate(targets) if j > source + 1]
        if not jumps:
            return h
        rows, dest = torch.tensor(jumps, device=h.device).unbind(1)
        delta = self.position(dest) - self.position.weight[source]
        full = len(jumps) == len(h)
        x = (h if full else h.index_select(0, rows)).float()
        adapted = self.norm(x + self.mlp(x + delta[:, None])).to(h.dtype)
        return adapted if full else h.index_copy(0, rows, adapted)

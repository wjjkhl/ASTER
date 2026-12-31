import torch
from torch import nn


class ScoringModel(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        width = dim // 4
        self.position = nn.Embedding(depth, width)
        self.mlp = nn.Sequential(nn.Linear(dim + 2 * width, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, cls, source, legal):
        pos = self.position.weight
        context = torch.cat((cls, pos[source].expand(len(cls), -1)), dim=1)
        targets = pos[source + 1:].expand(len(cls), -1, -1)
        inputs = torch.cat((context[:, None].expand(-1, targets.size(1), -1), targets), dim=2)
        raw = self.mlp(inputs).squeeze(-1)
        return raw.masked_fill(~legal, -torch.inf).softmax(-1)


class DynamicAdapter(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        self.position = nn.Embedding(depth, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, source, target):
        signal = self.position(target) - self.position.weight[source]
        return self.norm(h + self.mlp(h + signal[:, None]))

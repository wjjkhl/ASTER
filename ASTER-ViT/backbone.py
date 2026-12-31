import json
from collections import OrderedDict

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from prepare import weights

DIM = 768
HEADS = 12


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(DIM, 3 * DIM), proj=nn.Linear(DIM, DIM)))
        self.norm2 = nn.LayerNorm(DIM, eps=1e-6)
        self.mlp = nn.Sequential(OrderedDict(
            fc1=nn.Linear(DIM, 4 * DIM), act=nn.GELU(), fc2=nn.Linear(4 * DIM, DIM)
        ))

    def forward(self, h):
        n, tokens, width = h.shape
        qkv = self.attn.qkv(self.norm1(h)).reshape(n, tokens, 3, HEADS, width // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v)
        h = h + self.attn.proj(a.transpose(1, 2).reshape(n, tokens, width))
        return h + self.mlp(self.norm2(h))


class Encoder(nn.Module):
    dim, depth = DIM, 12

    def __init__(self, root, device):
        super().__init__()
        folder = weights(root)
        self.config = json.loads((folder / "config.json").read_text())["pretrained_cfg"]
        with torch.device("meta"):
            self.cls_token = nn.Parameter(torch.empty(1, 1, DIM))
            self.pos_embed = nn.Parameter(torch.empty(1, 197, DIM))
            self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(3, DIM, 16, stride=16)))
            self.blocks = nn.Sequential(*(Block() for _ in range(self.depth)))
            self.norm = nn.LayerNorm(DIM, eps=1e-6)
            self.head = nn.Linear(DIM, 1000)
        state = load_file(folder / "model.safetensors")
        self.load_state_dict(state, strict=True, assign=True)
        self.to(device).requires_grad_(False).eval()

    def embed(self, x, training=False):
        with torch.autocast("cuda", torch.bfloat16, enabled=training and x.is_cuda):
            patches = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
            return torch.cat((self.cls_token.expand(len(x), -1, -1), patches), dim=1) + self.pos_embed

    def block(self, i, h, training=False):
        with torch.autocast("cuda", torch.bfloat16, enabled=training and h.is_cuda):
            return self.blocks[i](h).float()

    def classify(self, h):
        return self.head(self.norm(h)[:, 0])

    def forward(self, x):
        return self.classify(self.blocks(self.embed(x)))

"""Dense causal Transformer. Shape order: width, layers, query heads, KV heads, FFN."""
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from tokenizer import VOCAB

CONFIGS = json.loads(Path(__file__).with_name("configs.json").read_text())


class Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x):
        rms = (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        return (x * rms.to(x.dtype)) * self.scale


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a*cos - b*sin, a*sin + b*cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d, h, kv, ff):
        super().__init__()
        self.h, self.kv, self.head = h, kv, d // h
        self.attn_norm, self.ff_norm = Norm(d), Norm(d)
        self.qkv = nn.Linear(d, d + 2*kv*self.head, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Linear(d, 2*ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x, cos, sin):
        batch, length, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).split([d, self.kv*self.head, self.kv*self.head], dim=-1)
        def heads(t):
            return t.reshape(batch, length, -1, self.head).transpose(1, 2)
        q, k = rotate(heads(q), cos, sin), rotate(heads(k), cos, sin)
        k = k.repeat_interleave(self.h // self.kv, dim=1)
        v = heads(v).repeat_interleave(self.h // self.kv, dim=1)
        result = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(result.transpose(1, 2).reshape(batch, length, d))
        gate, up = self.ff(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate)*up)


class Model(nn.Module):
    def __init__(self, size="3M"):
        super().__init__()
        d, layers, h, kv, ff = CONFIGS[size]
        self.emb = nn.Embedding(VOCAB, d)
        self.blocks = nn.ModuleList([Block(d, h, kv, ff) for _ in range(layers)])
        self.norm = Norm(d)
        head = d // h
        self.register_buffer("invfreq", 10000 ** (-torch.arange(0, head, 2).float()/head), persistent=False)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids):
        x = self.emb(ids)
        phase = torch.outer(torch.arange(ids.shape[1], device=x.device), self.invfreq)
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        for block in self.blocks:
            x = block(x, cos, sin)
        return F.linear(self.norm(x), self.emb.weight)


if __name__ == "__main__":
    # Meta tensors allow measuring the real module without allocating 500M weights.
    for name in CONFIGS:
        with torch.device("meta"):
            net = Model(name)
        print(name, sum(p.numel() for p in net.parameters()))

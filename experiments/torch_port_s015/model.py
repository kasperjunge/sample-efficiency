"""Portable decoder, with the original order of the 50 backbone tensors."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def suffix(rows):
    """Feature channels 0:5 and eligibility 5 are causal. 6 is loss-only."""
    out = np.zeros((*rows[:, :-1].shape, 7), np.float32)
    for row, features in zip(rows.tolist(), out):
        positions = {}
        start = 0
        for t, token in enumerate(row[:-1]):
            if token >= 8189:
                positions.clear()
                start = t + 1
                continue
            best, votes, mode, n = 0, {}, 0, 0
            for i in reversed(positions.get(token, ())):
                k = 1
                while k < 4 and i - k >= start and row[i - k] == row[t - k]:
                    k += 1
                if k > best:
                    best, votes, mode, n, distance = k, {}, 0, 0, t - i
                if k == best:
                    y = row[i + 1]
                    votes[y] = votes.get(y, 0) + 1
                    mode = max(mode, votes[y])
                    n += 1
            if n:
                features[t] = (
                    1,
                    best / 4,
                    math.log1p(n) / 6,
                    math.log1p(distance) / 6,
                    mode / n,
                    1,
                    votes.get(row[t + 1], 0) / n,
                )
            positions.setdefault(token, []).append(t)
    return torch.from_numpy(out)


def rotate(x, cos, sin):
    a, b = x.float().unflatten(-1, (32, 2)).unbind(-1)
    return (
        torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)
    )


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(512, eps=1e-5)
        self.qkv = nn.Linear(512, 768, bias=False)
        self.out = nn.Linear(512, 512, bias=False)
        self.norm2 = nn.RMSNorm(512, eps=1e-5)
        self.ff = nn.Linear(512, 2816, bias=False)
        self.down = nn.Linear(1408, 512, bias=False)

    def forward(self, x, cos, sin):
        z = self.qkv(self.norm1(x))
        q, k, v = z.unflatten(-1, (12, 64)).transpose(1, 2).split((8, 2, 2), 1)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        a = F.scaled_dot_product_attention(
            q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), is_causal=True
        )
        x = x + self.out(a.transpose(1, 2).flatten(2))
        g, u = self.ff(self.norm2(x)).chunk(2, -1)
        return x + self.down((g * g.sigmoid()) * u)


class Decoder(nn.Module):
    def __init__(self, joint=False):
        super().__init__()
        self.embed = nn.Embedding(8192, 512)
        self.blocks = nn.ModuleList(Block() for _ in range(8))
        self.norm = nn.RMSNorm(512, eps=1e-5)
        self.gate = nn.Linear(517, 1, bias=False) if joint else None
        angle = torch.outer(
            torch.arange(512).float(), 10000 ** (-torch.arange(32) / 32)
        )
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        for name, p in self.named_parameters():
            if name == "gate.weight":
                nn.init.zeros_(p)
            elif p.ndim == 2:
                nn.init.normal_(
                    p,
                    std=0.005 if name.endswith(("out.weight", "down.weight")) else 0.02,
                )

    def forward(self, ids, dtype=torch.float32):
        # FP32 masters and gate. Explicit casting also works without autocast.
        if self.embed.weight.dtype != dtype:
            params = {
                k: v.to(dtype) for k, v in self.named_parameters() if k != "gate.weight"
            }
            return torch.func.functional_call(self, params, (ids, dtype))
        x = self.embed(ids)
        n = ids.shape[1]
        for block in self.blocks:
            x = block(x, self.cos[:n], self.sin[:n])
        z = self.norm(x)
        return F.linear(z, self.embed.weight).float(), z.float()

    def probability(self, z, features):
        if self.gate is None:
            raise ValueError("plain decoder has no learned gate")
        x = torch.cat((z, features[..., :5]), -1)
        return (self.gate(x).squeeze(-1) - 2.944439).sigmoid() * features[..., 5]


def losses(logits, labels):
    return logits.logsumexp(-1) - logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def mixture(nll, gate, q):
    return -((1 - gate) * (-nll).exp() + gate * q).clamp_min(1e-30).log()


@torch.no_grad()
def load_weights(model, path):
    if path.suffix == ".pt":
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return
    from safetensors import safe_open

    params = list(model.parameters())
    if path.suffix == ".npy":
        flat = np.load(path)
        assert flat.size == sum(p.numel() for p in params)
        i = 0
        for p in params:
            p.copy_(torch.from_numpy(flat[i : i + p.numel()]).view_as(p))
            i += p.numel()
    else:
        with safe_open(str(path), framework="pt", device="cpu") as src:
            if (len(src.keys()) == 51) != (model.gate is not None):
                raise ValueError("checkpoint architecture mismatch")
            for i, p in enumerate(params):
                w = src.get_tensor(str(i))
                if i == 50:
                    w = w.unsqueeze(0)
                assert p.shape == w.shape, (i, p.shape, w.shape)
                p.copy_(w)

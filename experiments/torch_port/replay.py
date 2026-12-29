"""E002 paired replay experiment, with native PyTorch initialization."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sample_efficiency.data import DATA, dataset


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384, bias=False)
        self.project = nn.Linear(128, 128, bias=False)
        self.norm2 = nn.LayerNorm(128)
        self.ff = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))

    def forward(self, x):
        q, k, v = (
            self.qkv(self.norm1(x))
            .unflatten(-1, (12, 32))
            .transpose(1, 2)
            .chunk(3, dim=1)
        )
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.project(z.transpose(1, 2).flatten(2))
        return x + self.ff(self.norm2(x))


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(8192, 128)
        self.position = nn.Parameter(torch.empty(512, 128))
        nn.init.normal_(self.token.weight, std=128**-0.5)
        nn.init.normal_(self.position, std=128**-0.5)
        self.layers = nn.Sequential(Layer(), Layer(), nn.LayerNorm(128))

    def forward(self, rows):
        x = self.layers(self.token(rows[:, :-1]) + self.position)
        logits = F.linear(x, self.token.weight)
        return F.cross_entropy(
            logits.flatten(0, 1), rows[:, 1:].flatten(), reduction="none"
        ).view(rows.size(0), 512)


def sample(train, width, seed):
    rng = np.random.default_rng(seed)
    pool = rng.choice(len(train), 8192, replace=False)
    sizes = width[train[pool, 1:]].sum(axis=1)
    pairs = pool[np.argsort(sizes, kind="stable")].reshape(-1, 2)
    same = np.sort(sizes).reshape(-1, 2)
    pairs = rng.permutation(pairs[same[:, 0] == same[:, 1]])[:1024]
    col = rng.integers(2, size=1024)
    a, b = (pairs[np.arange(1024), c] for c in (col, 1 - col))
    order = rng.permutation(1024)
    assert not np.intersect1d(a, b).size
    np.testing.assert_array_equal(
        width[train[a, 1:]].sum(1), width[train[b, 1:]].sum(1)
    )
    return a, a[order], b[order]


def fit(model, state, data, deadline):
    for batch in data.split(4):
        if time.monotonic() > deadline:
            raise TimeoutError("replay budget")
        model.zero_grad(set_to_none=True)
        model(batch).mean().backward()
        # The pilot used uncorrected AdamW, unlike the larger decoder.
        with torch.no_grad():
            for p, (m, v) in zip(model.parameters(), state, strict=True):
                m.mul_(0.9).add_(p.grad, alpha=0.1)
                v.mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
                p.mul_(1 - 0.002 * 0.01).addcdiv_(m, v.sqrt().add_(1e-8), value=-0.002)


@torch.no_grad()
def metrics(model, valid, first, width):
    def bits(data):
        return torch.cat(
            [model(x).cpu() for x in data.split(4)]
        ).double().numpy() / math.log(2)

    train_y = first[:, 1:].cpu().numpy()
    counts = np.bincount(train_y.ravel(), minlength=8192)
    y = valid[:, 1:].cpu().numpy()
    values = bits(valid)
    rare = counts[y] <= 16

    def score(mask):
        return float(values[mask].sum() / width[y[mask]].sum())

    familiar = train_y[:64]
    return {
        "validation": score(y < 8189),
        "rare": score((y < 8189) & rare),
        "common": score((y < 8189) & ~rare),
        "familiar": float(
            bits(first[:64])[familiar < 8189].sum() / width[familiar].sum()
        ),
    }


def run(args):
    deadline = time.monotonic() + args.seconds
    train, width = dataset("train", args.data)
    rows, _ = dataset("validation", args.data)

    def tensor(data):
        return torch.tensor(data.astype(np.int64), device=args.device)

    valid = tensor(rows)
    with args.output.open("x") as out:
        for seed in range(101, 107):
            torch.manual_seed(seed)
            a, r, f = sample(train, width, seed)
            first = tensor(train[a])
            base = Small().to(args.device)
            assert sum(p.numel() for p in base.parameters()) == 1509888
            state = [
                (torch.zeros_like(p), torch.zeros_like(p)) for p in base.parameters()
            ]
            fit(base, state, first, deadline)
            result = {
                "seed": seed,
                "device": args.device,
                "torch": str(torch.__version__),
                "base": metrics(base, valid, first, width),
                "train_bytes": int(width[train[np.r_[a, f], 1:]].sum()),
            }
            arms = [("replay", r), ("fresh", f), ("replica", f)]
            i = (seed - 101) % 3
            for name, ids in arms[i:] + arms[:i]:
                model = copy.deepcopy(base)
                fit(model, copy.deepcopy(state), tensor(train[ids]), deadline)
                result[name] = metrics(model, valid, first, width)
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
            print(
                seed,
                [
                    result[k]["validation"]
                    for k in ("base", "replay", "fresh", "replica")
                ],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA)
    run(p.parse_args())

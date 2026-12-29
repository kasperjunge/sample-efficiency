"""Score the decoder on the fixed validation split."""

import math

import numpy as np
import torch

from .data import RESULTS, read, sha
from .metrics import losses, mixture


def frozen_logits(z, f, state):
    x = torch.cat((z, f[..., :5] * 8), -1)
    return x @ state["skip"] + (x @ state["hidden"]).tanh() @ state["out"] - 2.944439


def frozen_state(seed, device, path=None):
    if path is None:
        path = RESULTS / f"E022-{seed}.npz"
        assert sha(path) == read(path.with_suffix(".json"))["sha256"]
    with np.load(path) as a:
        return {
            k: torch.tensor(a[k], device=device, dtype=torch.float32) for k in a.files
        }


@torch.no_grad()
def evaluate(model, rows, features, device, dtype, frozen=None, identity=False):
    totals = {}
    absent = correct = 0
    for i in range(0, len(rows), 4):
        ids = torch.tensor(rows[i : i + 4].astype(np.int64), device=device)
        f = features[i : i + 4].to(device)
        y = ids[:, 1:]
        logits, z = model(ids[:, :-1], dtype)
        nll = losses(logits, y)
        scores = {"raw": nll, "fixed": mixture(nll, 0.05 * f[..., 5], f[..., 6])}
        if model.gate is not None:
            scores["joint"] = mixture(nll, model.probability(z, f), f[..., 6])
        if frozen is not None:
            for k in ["short", "linear", "mlp"]:
                l = (
                    frozen_logits(z, f, frozen)
                    if k == "mlp"
                    else torch.cat((z, f[..., :5]), -1) @ frozen[k] - 2.944439
                )
                scores[k] = mixture(nll, l.sigmoid() * f[..., 5], f[..., 6])
        if identity:
            # First occurrence suffices here because validation has no in-row resets.
            x = ids[:, :-1]
            assert not (x[:, 1:] >= 8189).any()
            pos = torch.arange(x.size(1), device=device).expand_as(x)
            first = torch.full((len(ids), 8192), 512, device=device, dtype=x.dtype)
            first.scatter_reduce_(1, x, pos, "amin")
            mask = first.gather(1, y) > pos
            restricted = logits[..., :8189].masked_fill(
                first[:, None, :8189] <= pos[..., None], -torch.inf
            )
            scores["identity"] = losses(restricted, y).masked_fill(~mask, 0)
            # All suffix votes concern visible tokens. On absent targets the
            # gate scales their common mass and cancels in conditional identity.
            native = (
                scores["joint"] if model.gate is not None else scores.get("mlp", nll)
            )
            scores["absent"] = native.masked_fill(~mask, 0)
            scores["mass"] = scores["absent"] - scores["identity"]
            scores["seen"] = native.masked_fill(mask, 0)
            for name in ("raw", "fixed"):
                scores[name + "_absent"] = scores[name].masked_fill(~mask, 0)
            absent += mask.sum().item()
            correct += ((restricted.argmax(-1) == y) & mask).sum().item()
        for k, v in scores.items():
            totals[k] = totals.get(k, 0.0) + v.cpu().double().sum().item()
    report = {k: v / math.log(2) / 1085549 for k, v in totals.items()}
    if identity:
        assert absent == 139510
        report["top1"] = correct / absent
    return report

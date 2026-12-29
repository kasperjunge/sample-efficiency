"""Measure immediate transfer, keeping only selected prediction diagnostics."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from experiments.E032 import run as e32
from experiments.E033 import run as e33
from sample_efficiency.checkpoint import load_weights
from sample_efficiency.data import DATA, dataset, sha
from sample_efficiency.model import Decoder
from sample_efficiency.provenance import provenance

from .design import CONFIG, design


def check(w, g):
    a, b, x = w.tolist()
    p, q = g["pair"]
    for i, s in enumerate([a, b]):
        for seq in (s[:-1], s[1:]):
            if [seq.count(p), seq.count(q)] != g["counts"]:
                raise ValueError("frequency")
        if list(pairwise(s)).count((p, q)) != 1 - i:
            raise ValueError("adjacency")
    for key in ("focus", "other"):
        if not g[key]:
            raise ValueError("empty mask")
        for t in g[key]:
            if x[t + 1] != q or (x[t] == p) != (key == "focus"):
                raise ValueError("target")
            if key == "other" and any((x[t], q) in pairwise(s) for s in (a, b)):
                raise ValueError("control")


def measure(model, initial, w, g):
    check(w, g)
    ix = g["focus"] + g["other"]
    tops = []

    def capture(_, args, output):
        if not torch.is_grad_enabled():
            v, k = output[0][1, ix].softmax(-1).topk(3)
            tops.append([k.tolist(), v.tolist()])

    hook = model.register_forward_hook(capture)
    updates = []
    base = None
    try:
        for i in range(2):
            ids = torch.tensor(w[[i, 2]].astype(np.int64), device="mps")
            before, after = e33.update(model, initial, ids)
            if i and not np.array_equal(base, before[1]):
                raise ValueError("baseline")
            base = before[1]
            gains = before - after
            updates.append(
                {
                    "self": gains[0].mean(),
                    "all": gains[1].mean(),
                    "after": after[1, ix].tolist(),
                }
            )
    finally:
        hook.remove()
    return {
        "updates": updates,
        "before": base[ix].tolist(),
        "tops": [tops[0], tops[1], tops[3]],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    rows, widths = dataset("train")
    prefix = DATA / "prefix.safetensors"
    meta = {
        "provenance": provenance(),
        "config": CONFIG,
        "torch": str(torch.__version__),
        "device": "mps",
        "prefix": sha(prefix),
    }
    if (
        meta["prefix"] != e32.CONFIG["prefix_sha256"]
        or CONFIG["step"] != e33.CONFIG["step"]
        or meta["provenance"]["dirty"] is not False
    ):
        raise ValueError("protocol")
    groups = list(design(rows))
    if any(
        sum(g["article"] == k for g in groups) != CONFIG["per_panel"]
        for k in (False, True)
    ) or len({a for g in groups for a in g["articles"]}) != 3 * len(groups):
        raise ValueError("sample")
    model = Decoder()
    load_weights(model, prefix)
    model.to("mps").eval()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    args.directory.mkdir(parents=True, exist_ok=False)
    (args.directory / "run.json").write_text(json.dumps(meta, indent=2))
    with (args.directory / "probes.jsonl").open("x") as out:
        for g in groups:
            w = rows[g["rows"], :129]
            g["bytes"] = int(widths[w[:2, 1:]].sum())
            g.update(measure(model, initial, w, g))
            print(json.dumps(g, allow_nan=False), file=out, flush=True)
    if not all(torch.equal(v, initial[k]) for k, v in model.state_dict().items()):
        raise RuntimeError("reset")


if __name__ == "__main__":
    main()

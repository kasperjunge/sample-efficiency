"""One-step crossover using natural, intact training passages."""

import argparse
import itertools
import json
import tomllib
from pathlib import Path

import numpy as np
import torch

from experiments.E032 import run as e32
from experiments.E033 import run as e33
from experiments.E035.design import PRIOR as EARLIER
from experiments.E035.run import CONFIG as PREVIOUS
from sample_efficiency.checkpoint import load_weights
from sample_efficiency.data import DATA, dataset, sha
from sample_efficiency.model import Decoder
from sample_efficiency.provenance import provenance

from .design import PRIOR, alphabet, checks, completion_mask, design

CONFIG = tomllib.loads(Path(__file__).with_name("config.toml").read_text())


def measure(model, initial, windows, common, letters, device):
    probes = windows[2:]
    alpha = np.isin(probes[:, 1:], list(letters))
    frequent = np.isin(probes[:, 1:], list(common))
    completed = completion_mask(windows, letters)
    masks = {
        "completion": completed,
        "remaining": ~completed,
        "frequent": alpha & frequent,
        "uncommon": alpha & ~frequent,
        "nonletter": ~alpha,
    }
    baseline = None
    updates = []
    for source in windows[:2]:
        ids = torch.tensor(np.vstack([source, probes]).astype(np.int64), device=device)
        before, after = e33.update(model, initial, ids)
        if baseline is not None and not np.array_equal(baseline, before[1:]):
            raise ValueError("Changed baseline")
        baseline = before[1:]
        gains = before - after
        record = {"self": gains[0].mean(), "all": gains[1:].mean(1).tolist()}
        for name, mask in masks.items():
            record[name] = [
                float(g[m].mean()) if m.any() else None
                for g, m in zip(gains[1:], mask, strict=True)
            ]
        updates.append(record)
    return {
        "updates": updates,
        "baseline": baseline.mean(axis=1).tolist(),
        "counts": {k: m.sum(1).tolist() for k, m in masks.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    rows, widths = dataset("train")
    prefix = DATA / "prefix.safetensors"
    if (
        sha(prefix) != e32.CONFIG["prefix_sha256"]
        or sha(EARLIER) != PREVIOUS["prior_sha256"]
        or sha(PRIOR) != CONFIG["prior_sha256"]
        or CONFIG["step"] != e33.CONFIG["step"]
    ):
        raise ValueError("Protocol mismatch")
    common = np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:]
    common = set(common.tolist())
    letters = alphabet()
    metadata = {
        "provenance": provenance(),
        "config": CONFIG,
        "torch": str(torch.__version__),
        "device": args.device,
    }
    groups = list(itertools.islice(design(rows), CONFIG["groups"]))
    if len({a for g in groups for a in g["articles"]}) != 4 * CONFIG["groups"]:
        raise ValueError("Article reuse or insufficient groups")
    model = Decoder()
    load_weights(model, prefix)
    model.to(args.device).eval()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    args.directory.mkdir(parents=True, exist_ok=False)
    (args.directory / "run.json").write_text(json.dumps(metadata, indent=2))
    with (args.directory / "probes.jsonl").open("x") as stream:
        for i, g in enumerate(groups, 1):
            windows = rows[g["rows"], :129]
            g.update(checks(windows, common, letters))
            g["bytes"] = widths[windows[:, 1:]].sum(axis=1).tolist()
            g.update(measure(model, initial, windows, common, letters, args.device))
            print(json.dumps(g, allow_nan=False), file=stream, flush=True)
            if i % 32 == 0:
                print(i, "groups complete", flush=True)
    if not all(torch.equal(v, initial[k]) for k, v in model.state_dict().items()):
        raise RuntimeError("Checkpoint reset failed")


if __name__ == "__main__":
    main()

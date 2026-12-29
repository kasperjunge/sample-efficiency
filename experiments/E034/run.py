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
from sample_efficiency.checkpoint import load_weights
from sample_efficiency.data import DATA, dataset, sha
from sample_efficiency.model import Decoder
from sample_efficiency.provenance import provenance

from .design import design

CONFIG = tomllib.loads(Path(__file__).with_name("config.toml").read_text())


def summarise(before, after, common):
    diff = before - after
    gains = diff[1:]
    out = {"self": diff[0].mean(), "all": gains.mean(1).tolist()}
    for key, mask in [("common", common), ("uncommon", ~common)]:
        out[key] = (
            [g[m].mean() for g, m in zip(gains, mask, strict=True)]
            if mask.any(1).all()
            else None
        )
    return out


def measure(model, initial, windows, common, device):
    probes = windows[2:]
    mask = np.isin(probes[:, 1:], common)
    baseline = None
    updates = []
    for source in windows[:2]:
        ids = torch.tensor(np.vstack([source, probes]).astype(np.int64), device=device)
        before, after = e33.update(model, initial, ids)
        if baseline is not None and not np.array_equal(baseline, before[1:]):
            raise ValueError("Changed baseline")
        baseline = before[1:]
        updates.append(summarise(before, after, mask))
    return {
        "updates": updates,
        "baseline": baseline.mean(axis=1).tolist(),
        "common_counts": mask.sum(1).tolist(),
    }


def bigrams(row):
    return set(itertools.pairwise(row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    rows, widths = dataset("train")
    prefix = DATA / "prefix.safetensors"
    if (
        sha(prefix) != e32.CONFIG["prefix_sha256"]
        or CONFIG["step"] != e33.CONFIG["step"]
    ):
        raise ValueError("Protocol mismatch")
    common = np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:]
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
            for source, counts in zip(windows[:2], g["shared"], strict=True):
                for probe, count in zip(windows[2:], counts, strict=True):
                    if (set(source) & set(probe)) - set(common) or np.isin(
                        probe[1:], source
                    ).sum() != count:
                        raise ValueError("Invalid vocabulary control")
            g["bigrams"] = [
                [len(bigrams(s) & bigrams(p)) for p in windows[2:]] for s in windows[:2]
            ]
            g["bytes"] = widths[windows[:, 1:]].sum(axis=1).tolist()
            g.update(measure(model, initial, windows, common, args.device))
            print(json.dumps(g, allow_nan=False), file=stream, flush=True)
            if i % 32 == 0:
                print(i, "groups complete", flush=True)
    if not all(torch.equal(v, initial[k]) for k, v in model.state_dict().items()):
        raise RuntimeError("Checkpoint reset failed")


if __name__ == "__main__":
    main()

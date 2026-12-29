"""One independent FP32 update per anchor. Training rows only."""

import argparse
import json
import math
import tomllib
from pathlib import Path

import numpy as np
import torch

from sample_efficiency.checkpoint import load_weights
from sample_efficiency.data import DATA, dataset, sha
from sample_efficiency.metrics import losses
from sample_efficiency.model import Decoder
from sample_efficiency.provenance import provenance

CONFIG = tomllib.loads(Path(__file__).with_name("config.toml").read_text())


def features(row, common):
    tokens = set(row)
    masked = [x if x in common else -1 for x in row]
    patterns = {
        t for t in zip(masked, masked[1:], masked[2:]) if -1 in t and t != (-1, -1, -1)
    }
    return patterns, tokens - common, tokens & common


def cosine(a, b):
    return len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.0


def select(rows, common):
    ref = features(rows[0], common)
    sim = np.array(
        [[cosine(a, b) for a, b in zip(ref, features(row, common))] for row in rows]
    )
    pool = np.flatnonzero(sim[:, 1] <= 0.5)
    pool = pool[pool >= 2]
    selected = [0, 1]
    for axis in (0, 1):
        high = pool[sim[pool, axis].argmax()]
        lower = pool[sim[pool, axis] <= np.median(sim[pool, axis])]
        lower = lower[lower != high]
        distance = np.linalg.norm((sim[lower] - sim[high])[:, [1 - axis, 2]], axis=1)
        low = lower[distance.argmin()]
        selected.extend([high, low])
        pool = pool[(pool != high) & (pool != low)]
    return selected, sim[selected]


def groups(rows):
    # Reject repeated windows even when the duplicates straddle the split.
    windows = np.ascontiguousarray(rows[:, : CONFIG["targets"] + 1])
    keys = windows.view(np.dtype((np.void, windows.strides[0]))).ravel()
    _, ids, counts = np.unique(keys, return_index=True, return_counts=True)
    eligible = np.sort(ids[(counts == 1) & (ids >= 52016)])
    shape = CONFIG["anchors"], CONFIG["group"]
    return np.random.default_rng(CONFIG["seed"]).choice(
        eligible, size=shape, replace=False
    )


def score(model, ids):
    logits, _ = model(ids[:, :-1])
    return losses(logits, ids[:, 1:]).mean(dim=1)


def probe(model, initial, ids):
    model.zero_grad(set_to_none=True)
    score(model, ids[:1]).sum().backward()
    with torch.no_grad():
        before = score(model, ids)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf"), error_if_nonfinite=True
        ).item()
        if norm <= 0:
            raise ValueError("zero gradient")
        for p in model.parameters():
            p.add_(p.grad, alpha=-CONFIG["step"] / norm)
        after = score(model, ids)
        model.load_state_dict(initial)
    return before.tolist(), after.tolist(), norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    rows, widths = dataset("train")
    prefix = DATA / "prefix.safetensors"
    if sha(prefix) != CONFIG["prefix_sha256"]:
        raise ValueError("Wrong prefix")
    common = set(
        np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:].tolist()
    )
    batches = groups(rows)
    model = Decoder()
    load_weights(model, prefix)
    model.to(args.device).eval()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    args.directory.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        provenance=provenance(),
        config=CONFIG,
        torch=str(torch.__version__),
        device=args.device,
    )
    (args.directory / "run.json").write_text(json.dumps(metadata, indent=2))
    with (args.directory / "probes.jsonl").open("x") as stream:
        for i, batch in enumerate(batches, 1):
            windows = rows[batch, : CONFIG["targets"] + 1]
            indices, sim = select(windows.tolist(), common)
            sample = windows[indices]
            ids = torch.tensor(sample.astype(np.int64), device=args.device)
            before, after, norm = probe(model, initial, ids)
            record = dict(
                rows=batch[indices].tolist(),
                similarities=sim.tolist(),
                before=before,
                after=after,
                norm=norm,
                bytes=widths[sample[:, 1:]].sum(axis=1).tolist(),
            )
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            if i % 32 == 0:
                print(i, "anchors complete", flush=True)
    if not all(torch.equal(v, initial[k]) for k, v in model.state_dict().items()):
        raise RuntimeError("Checkpoint reset failed")


if __name__ == "__main__":
    main()

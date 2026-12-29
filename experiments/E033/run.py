"""Cross two intact source updates with two orders of the same target tokens."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import torch

from experiments.E032 import run as previous
from sample_efficiency.checkpoint import load_weights
from sample_efficiency.data import DATA, dataset, sha
from sample_efficiency.metrics import losses
from sample_efficiency.model import Decoder
from sample_efficiency.provenance import provenance

CONFIG = tomllib.loads(Path(__file__).with_name("config.toml").read_text())


def groups(rows, rng):
    prior = previous.groups(rows)
    windows = np.ascontiguousarray(rows[:, :129])
    keys = windows.view(np.dtype((np.void, windows.strides[0]))).ravel()
    _, ids, counts = np.unique(keys, return_index=True, return_counts=True)
    eligible = np.setdiff1d(ids[(counts == 1) & (ids >= 52016)], prior)
    return rng.choice(
        eligible, size=(CONFIG["groups"], 1 + CONFIG["candidates"]), replace=False
    )


def reorder(row, rng):
    blocks = row[1:].reshape(-1, CONFIG["block"])
    while True:
        order = rng.permutation(len(blocks))
        if order[0] != 0 and not (np.diff(order) == 1).any():
            return np.r_[row[0], blocks[order].ravel()], order


def select(windows, common, rng):
    probes, orders = zip(*(reorder(windows[0], rng) for _ in range(2)))
    patterns = [previous.features(p.tolist(), common)[0] for p in probes]
    lex = previous.features(windows[0].tolist(), common)[1]
    pool = []
    scores = []
    for i, row in enumerate(windows[1:].tolist(), 1):
        pattern, words, _ = previous.features(row, common)
        if previous.cosine(lex, words) <= 0.5:
            pool.append(i)
            scores.append([previous.cosine(pattern, t) for t in patterns])
    scores = np.array(scores)
    delta = scores[:, 0] - scores[:, 1]
    if not delta.min() < 0 < delta.max():
        raise ValueError("No crossover")
    pair = [delta.argmax(), delta.argmin()]
    return np.array(pool)[pair], np.stack(probes), np.stack(orders), scores[pair]


def nll(model, ids):
    logits, _ = model(ids[:, :-1])
    return losses(logits, ids[:, 1:])


def update(model, initial, ids):
    model.zero_grad(set_to_none=True)
    nll(model, ids[:1]).mean().backward()
    with torch.no_grad():
        before = nll(model, ids)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf"), error_if_nonfinite=True
        ).item()
        if norm <= 0:
            raise ValueError("Invalid norm")
        for p in model.parameters():
            p.add_(p.grad, alpha=-CONFIG["step"] / norm)
        after = nll(model, ids)
        model.load_state_dict(initial)
    return before.cpu().double().numpy(), after.cpu().double().numpy()


def measure(model, initial, sources, probes, device):
    if (
        not np.array_equal(np.sort(probes[0, 1:]), np.sort(probes[1, 1:]))
        or probes[0, 0] != probes[1, 0]
    ):
        raise ValueError("Unbalanced targets")
    records = []
    baseline = None
    for source in sources:
        ids = torch.tensor(np.vstack([source, probes]).astype(np.int64), device=device)
        before, after = update(model, initial, ids)
        if baseline is not None and not np.array_equal(baseline, before[1:]):
            raise ValueError("Baseline changed after reset")
        baseline = before[1:]
        gains = before - after
        shared = np.isin(probes[:, 1:], source)
        early = np.broadcast_to(np.arange(128) % 4 < 2, shared.shape)
        masks = {
            "all": np.ones_like(shared),
            "shared": shared,
            "absent": ~shared,
            "early": early,
            "late": ~early,
        }
        rec = {"self": gains[0].mean(), "shared_count": int(shared[0].sum())}
        for name, mask in masks.items():
            n, m = mask.sum(axis=1)
            if n != m:
                raise ValueError("Unbalanced subgroup")
            rec[name] = (
                gains[1:][mask].reshape(2, n).mean(axis=1).tolist() if n else None
            )
        records.append(rec)
    return records, baseline.mean(axis=1).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    rows, widths = dataset("train")
    prefix = DATA / "prefix.safetensors"
    if sha(prefix) != previous.CONFIG["prefix_sha256"]:
        raise ValueError("Wrong prefix")
    common = set(
        np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:].tolist()
    )
    rng = np.random.default_rng(CONFIG["seed"])
    batches = groups(rows, rng)
    model = Decoder()
    load_weights(model, prefix)
    model.to(args.device).eval()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    args.directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "provenance": provenance(),
        "config": CONFIG,
        "torch": str(torch.__version__),
        "device": args.device,
    }
    (args.directory / "run.json").write_text(json.dumps(metadata, indent=2))
    with (args.directory / "probes.jsonl").open("x") as stream:
        for i, batch in enumerate(batches, 1):
            windows = rows[batch, :129]
            pair, probes, orders, sim = select(windows, common, rng)
            sources = windows[pair]
            rec, base = measure(model, initial, sources, probes, args.device)
            result = {
                "rows": batch[[0, *pair]].tolist(),
                "orders": orders.tolist(),
                "similarity": sim.tolist(),
                "baseline": base,
                "updates": rec,
                "gradient_bytes": int(widths[sources[:, 1:]].sum()),
                "probe_bytes": int(widths[probes[:, 1:]].sum()),
            }
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            if i % 32 == 0:
                print(i, "groups complete", flush=True)
    if not all(torch.equal(v, initial[k]) for k, v in model.state_dict().items()):
        raise RuntimeError("Checkpoint reset failed")


if __name__ == "__main__":
    main()

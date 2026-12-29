"""Retrospective panel. Run as a module. Reads the E005 prefix. Writes no weights."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.E032 import run as e32
from experiments.E033 import run as e33
from experiments.E035.design import alphabet
from experiments.E036.design import completion_mask
from sample_efficiency.checkpoint import load_weights
from sample_efficiency.data import DATA, dataset, read, sha
from sample_efficiency.model import Decoder


def vocab():
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    mapping = {chr(i): i for i in bs}
    mapping.update(
        {chr(256 + i): b for i, b in enumerate(sorted(set(range(256)) - set(bs)))}
    )
    return {
        i: bytes(mapping[c] for c in s)
        for s, i in read(DATA / "tokenizer.json")["model"]["vocab"].items()
    }


def effect(r, key="all"):
    if "updates" not in r:
        g = np.subtract(r["before"], r["after"])
        return g[2] - g[3]
    a, b = [u[key] for u in r["updates"]]
    return (a[0] - a[1] + b[1] - b[0]) / 2


def panel(n, records):
    x = np.array([effect(r) for r in records])
    sel = list(np.random.default_rng(37000 + n).choice(len(x), 3, replace=False))
    sel.extend([np.argmin(abs(x - np.median(x))), x.argmax(), x.argmin()])
    if n == 36:
        y = [effect(r, "completion") for r in records]
        sel.extend([np.argmax(y), np.argmin(y)])
    return list(map(int, sel))


def reconstruct(n, r, rows):
    w = rows[r["rows"], :129]
    if n == 32:
        return [w]
    if n == 33:
        probes = np.stack(
            [np.r_[w[0, 0], w[0, 1:].reshape(-1, 4)[o].ravel()] for o in r["orders"]]
        )
        return [np.vstack([source, probes]) for source in w[1:]]
    return [w[[i, 2, 3]] for i in range(2)]


def replay(model, initial, batch):
    ids = torch.tensor(batch.astype(np.int64), device="mps")
    top = []

    def capture(_, args, output):
        if not torch.is_grad_enabled():
            values, indices = output[0].log_softmax(-1).topk(3)
            top.append((indices.cpu().numpy(), values.exp().cpu().numpy()))

    hook = model.register_forward_hook(capture)
    try:
        before, after = e33.update(model, initial, ids)
    finally:
        hook.remove()
    return before, after, top


def main():
    rows, _ = dataset("train")
    prefix = DATA / "prefix.safetensors"
    assert sha(prefix) == e32.CONFIG["prefix_sha256"]
    model = Decoder()
    load_weights(model, prefix)
    model.to("mps").eval()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    table = vocab()

    def text(ids):
        return b"".join(table.get(int(i), b"|") for i in ids).decode(errors="replace")

    letters = alphabet()
    hashes = {
        name: digest
        for digest, name in (
            line.split()
            for line in Path("researchbook/results.sha256").read_text().splitlines()
        )
    }
    for n in range(32, 37):
        path = Path(f"results/E0{n}/run1/probes.jsonl")
        assert sha(path) == hashes[str(path)]
        records = list(map(json.loads, path.read_text().splitlines()))
        if n == 36:
            pairs = Counter()
            for r in records:
                w = rows[r["rows"], :129]
                for p, mask in zip(w[2:], completion_mask(w, letters), strict=True):
                    for t in np.flatnonzero(mask):
                        pairs[tuple(text([v]) for v in p[t : t + 2])] += 1
            print(json.dumps({"pairs": pairs.most_common()}))
        for label, i in zip(
            [
                "random1",
                "random2",
                "random3",
                "median",
                "high",
                "low",
                "completion_high",
                "completion_low",
            ],
            panel(n, records),
        ):
            r = records[i]
            batches = reconstruct(n, r, rows)
            runs = [replay(model, initial, b) for b in batches]
            errors = []
            for j, (before, after, _) in enumerate(runs):
                if n == 32:
                    for pred, k in [(before, "before"), (after, "after")]:
                        errors.extend(abs(pred.mean(1) - r[k]))
                        np.testing.assert_allclose(
                            pred.mean(1), r[k], atol=2e-6, rtol=0
                        )
                else:
                    errors.extend(
                        abs(
                            (before - after).mean(1)
                            - [r["updates"][j]["self"], *r["updates"][j]["all"]]
                        )
                    )
                    np.testing.assert_allclose(
                        (before - after).mean(1),
                        [r["updates"][j]["self"], *r["updates"][j]["all"]],
                        atol=1e-6,
                        rtol=0,
                    )
            cases = []
            for j, probe in enumerate(batches[0][1:], 1):
                order = [0] if n == 32 else [j - 1, 2 - j]
                gains = [(runs[k][0] - runs[k][1])[j] for k in order]
                delta = gains[0] - (gains[-1] if n != 32 else 0)
                offsets = [int(delta.argmax()), int(delta.argmin())]
                if n == 36:
                    offsets.extend(
                        map(
                            int,
                            np.flatnonzero(
                                completion_mask(rows[r["rows"], :129], letters)[j - 1]
                            ),
                        )
                    )
                for t in dict.fromkeys(offsets):
                    b, a, top = runs[order[0]]
                    cases.append(
                        {
                            "probe": j,
                            "t": t,
                            "context": text(probe[max(0, t - 8) : t + 1]),
                            "target": text([probe[t + 1]]),
                            "following": text(probe[t + 2 : t + 5]),
                            "prob": [
                                float(np.exp(-v[j, t]))
                                for v in (
                                    (b, a) if n == 32 else (b, a, runs[order[1]][1])
                                )
                            ],
                            "alternatives": [
                                [
                                    (text([k]), float(p))
                                    for k, p in zip(ids[j, t], ps[j, t], strict=True)
                                ]
                                for ids, ps in top
                            ],
                            "delta": float(delta[t]),
                        }
                    )
            print(
                json.dumps(
                    {
                        "n": n,
                        "label": label,
                        "i": i,
                        "rows": r["rows"],
                        "effect": effect(r),
                        "sources": [text(b[0]) for b in batches],
                        "probes": [text(p) for p in batches[0][1:]],
                        "cases": cases,
                        "max_error": max(errors),
                    }
                ),
                flush=True,
            )
    assert all(torch.equal(v, initial[k]) for k, v in model.state_dict().items())


if __name__ == "__main__":
    main()

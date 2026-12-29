"""Estimate uncertainty over independent four-passage groups."""

import json

import numpy as np

from .verify import contrast, read


def estimate(values):
    x = np.array([v for v in values if v is not None])
    if not len(x):
        return None
    means = np.random.default_rng(3602).choice(x, (10000, len(x))).mean(axis=1)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "ci": np.percentile(means, [2.5, 97.5]).tolist(),
        "positive": int((x > 0).sum()),
        "median": float(np.median(x)),
    }


def contribution(r, key):
    a, b = r["updates"]
    x, y = r["counts"][key]
    return (x * (a[key][0] - b[key][0]) + y * (b[key][1] - a[key][1])) / 256


def report(records):
    out = {
        k: estimate(contrast(r, k) for r in records)
        for k in ("all", "completion", "remaining", "uncommon")
    }
    for k in ("completion", "remaining"):
        out[k + "_contribution"] = estimate(contribution(r, k) for r in records)
    for r in records:
        if (
            abs(
                contrast(r)
                - sum(contribution(r, k) for k in ("completion", "remaining"))
            )
            > 1e-12
        ):
            raise ValueError("Partition mismatch")
    for k in ("all", "completion", "remaining"):
        m = np.array([[u[k] for u in r["updates"]] for r in records])
        out[k + "_aligned"] = estimate((m[:, 0, 0] + m[:, 1, 1]) / 2)
        out[k + "_crossed"] = estimate((m[:, 0, 1] + m[:, 1, 0]) / 2)
    for k in ("letter", "other", "shared", "common", "pairs", "nonletter_pairs"):
        m = np.array([r[k] for r in records])
        d = np.stack([m[:, 0, 0] - m[:, 0, 1], m[:, 1, 1] - m[:, 1, 0]])
        out[k] = {"mean_gap": float(d.mean()), "mae": float(abs(d).mean())}
    out["self_positive"] = sum(u["self"] > 0 for r in records for u in r["updates"])
    out["source_bytes"] = sum(sum(r["bytes"][:2]) for r in records)
    out["positions"] = sum(sum(r["counts"]["completion"]) for r in records)
    return out


if __name__ == "__main__":
    print(json.dumps(report(read()), indent=2, allow_nan=False))

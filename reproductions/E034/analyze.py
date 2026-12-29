"""Estimate uncertainty over independent four-passage groups."""

import json

import numpy as np

from .verify import contrast, read


def estimate(values):
    x = np.array([v for v in values if v is not None])
    if not len(x):
        return None
    means = np.random.default_rng(3402).choice(x, (10000, len(x))).mean(axis=1)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "ci": np.percentile(means, [2.5, 97.5]).tolist(),
        "positive": int((x > 0).sum()),
        "median": float(np.median(x)),
    }


def report(records):
    out = {
        key: estimate(contrast(r, key) for r in records)
        for key in ["all", "common", "uncommon"]
    }
    out["equal_bigrams"] = estimate(
        contrast(r) for r in records if all(a == b for a, b in r["bigrams"])
    )
    for label, m in [
        ("gain", np.array([[u["all"] for u in r["updates"]] for r in records])),
        ("pattern", np.array([r["similarity"] for r in records])),
    ]:
        aligned = (m[:, 0, 0] + m[:, 1, 1]) / 2
        crossed = (m[:, 0, 1] + m[:, 1, 0]) / 2
        out[label] = [float(x.mean()) for x in (aligned, crossed, aligned - crossed)]
    np.testing.assert_allclose(out["all"]["mean"], out["gain"][2], atol=1e-14)
    out["self_positive"] = sum(u["self"] > 0 for r in records for u in r["updates"])
    out["source_bytes"] = sum(sum(r["bytes"][:2]) for r in records)
    for k in ["common", "shared"]:
        out[k + "_mae"] = float(np.mean([abs(x - y) for r in records for x, y in r[k]]))
    return out


if __name__ == "__main__":
    print(json.dumps(report(read()), indent=2, allow_nan=False))

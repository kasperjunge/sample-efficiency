"""Full, group-resampled analysis. Run as a module from the project root."""

import json

import numpy as np

from .verify import paired, read


def estimate(values):
    x = np.asarray([v for v in values if v is not None])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite transfer")
    rng = np.random.default_rng(3302)
    samples = rng.choice(x, size=(10000, len(x))).mean(axis=1)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "ci": np.percentile(samples, [2.5, 97.5]).tolist(),
        "positive": int((x > 0).sum()),
        "median": float(np.median(x)),
    }


def analyze(records):
    out = {
        key: estimate(paired(r, key) for r in records)
        for key in ["all", "shared", "absent", "early", "late"]
    }
    gains = np.array([[a["all"] for a in r["updates"]] for r in records])
    sim = np.array([r["similarity"] for r in records])
    for name, m in [("transfer", gains), ("similarity", sim)]:
        aligned = (m[:, 0, 0] + m[:, 1, 1]) / 2
        crossed = (m[:, 0, 1] + m[:, 1, 0]) / 2
        out[name] = {
            "aligned": estimate(aligned),
            "crossed": estimate(crossed),
            "gap": estimate(aligned - crossed),
        }
    np.testing.assert_allclose(
        out["all"]["mean"], out["transfer"]["gap"]["mean"], atol=1e-14
    )
    out["self_positive"] = sum(a["self"] > 0 for r in records for a in r["updates"])
    out["gradient_bytes"] = sum(r["gradient_bytes"] for r in records)
    out["probe_bytes_per_source_pass"] = sum(r["probe_bytes"] for r in records)
    out["mean_absolute_baseline_gap"] = float(
        np.mean([abs(r["baseline"][0] - r["baseline"][1]) for r in records])
    )
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(read()), allow_nan=False, indent=2))

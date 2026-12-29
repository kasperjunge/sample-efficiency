"""Recompute the preregistered paired contrasts from the local E032 trace."""

import json
from pathlib import Path

import numpy as np


def analyze(records):
    if len(records) != 192 or len({i for r in records for i in r["rows"]}) != 192 * 6:
        raise ValueError("Expected 192 disjoint six-passage probes")
    gains = np.array([np.subtract(r["before"], r["after"]) for r in records])
    sim = np.array([r["similarities"] for r in records])
    if not np.isfinite(gains).all() or not np.isfinite(sim).all():
        raise ValueError("Nonfinite measurements")
    draws = np.random.default_rng(3202).integers(0, len(records), (10000, len(records)))

    def estimate(x):
        lo, hi = np.percentile(x[draws].mean(axis=1), [2.5, 97.5])
        return {
            "mean": float(x.mean()),
            "ci": [float(lo), float(hi)],
            "wins": int((x > 0).sum()),
        }

    names = [
        "self",
        "random",
        "structure",
        "structure_control",
        "lexical",
        "lexical_control",
    ]
    out = {k: estimate(gains[:, i]) for i, k in enumerate(names)}
    for axis, (name, i) in enumerate([("structure", 2), ("lexical", 4)]):
        diff = sim[:, i] - sim[:, i + 1]
        effect = estimate(gains[:, i] - gains[:, i + 1])
        effect["mean_similarity_gap"] = diff.mean(axis=0).tolist()
        effect["match_errors"] = np.abs(diff[:, [1 - axis, 2]]).mean(axis=0).tolist()
        out[name + "_contrast"] = effect
    out["gradient_bytes"] = sum(r["bytes"][0] for r in records)
    out["probe_bytes_per_pass"] = sum(sum(r["bytes"]) for r in records)
    out["structure_minus_control"] = out["structure_contrast"]["mean"]
    return out


if __name__ == "__main__":
    path = Path("results/E032/run1/probes.jsonl")
    result = analyze([json.loads(line) for line in path.read_text().splitlines()])
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2))

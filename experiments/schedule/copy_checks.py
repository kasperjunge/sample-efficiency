"""Causality, normalization and leave-block sensitivity checks for E019."""

import json
import time
from pathlib import Path

import numpy as np
from copy_screen import cache, matches

assert matches([1, 2, 1, 2]) == (2, [2])
assert matches([1, 1, 1]) == (2, [2])
assert matches([1, 2, 3]) == (0, [])
assert matches([1, 2, 1, 3, 1]) == (1, [1, 3])
for prefix in (
    [1, 2, 1, 3, 1],
    [1, 1, 1],
    [1, 2, 3, 1, 2, 3, 1, 2],
    [1, 2, 8189, 2, 1],
    [8190],
    [1, 2, 8191, 3, 3],
):
    # Identical visible history. Enumerate every possible in-history next ID.
    probs = []
    for target in range(1, 5):
        row = np.full((1, 513), 8191, dtype=int)
        row[0, : len(prefix)] = prefix
        row[0, len(prefix)] = target
        probs.append(cache(row, time.time() + 5)[0, len(prefix) - 1])
    a = np.array(probs)
    assert np.all(a[:, :2] == a[0, :2])
    assert np.allclose(a[:, 2:].sum(axis=0), np.repeat(a[0, :2] > 0, 2))
d = np.load("results/E019.npz")
h, k, r, rs, s, ss = d["cache"].transpose(2, 0, 1)
sizes = d["sizes"]
out = {}
for seed in ("42", "43"):
    nll = d[seed]
    gain = np.where(
        (k > 0) & (sizes > 0), np.log1p(0.05 * (s * np.exp(nll) - 1)) / np.log(2), 0
    )

    def omit(values):
        return values.sum() - values.reshape(21, -1).sum(axis=1)

    drops = omit(gain) / omit(sizes)
    assert (
        abs(
            gain.sum() / sizes.sum()
            - json.loads(Path("results/E019-summary.json").read_text())[seed]["suffix"][
                "net"
            ]
        )
        < 1e-10
    )
    out[seed] = {
        "omit_25_min": float(drops.min()),
        "omit_25_max": float(drops.max()),
        "no_unigram_match_gain": float(gain[k >= 2].sum() / sizes.sum()),
    }
print(json.dumps(out, indent=2))

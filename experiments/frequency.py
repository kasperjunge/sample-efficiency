"""E003. Offline count diagnostic using the same paired draws as E002."""

import json
from statistics import mean

import numpy as np
from replay import guard, sample, train, valid, width


def counts(ids):
    return np.bincount(train[ids, 1:].ravel(), minlength=8192)[:8189]


def bits(c):
    smoothed = c + 0.5
    return -np.log2(smoothed / smoothed.sum())


def trial(seed):
    guard()
    first, _, fresh = sample(seed)
    unused = np.setdiff1d(np.arange(len(train)), np.r_[first, fresh])
    independent = np.random.default_rng(seed + 1000).choice(unused, 1024, replace=False)
    a, b = counts(first), counts(fresh)
    held = np.bincount(valid[:, 1:].ravel(), minlength=8192)[:8189]
    gain = (bits(2 * a) - bits(a + b)) * held
    size = width[:8189] * held

    def score(mask):
        return float(gain[mask].sum() / size[mask].sum())

    result = {"seed": seed, "overall": float(gain.sum() / size.sum())}
    for label, group in (("first", a), ("independent", counts(independent))):
        rare = group <= 16
        result[label + "_rare"] = score(rare)
        result[label + "_common"] = score(~rare)
        result[label + "_spread"] = score(rare) - score(~rare)
    return result


rows = [trial(seed) for seed in range(101, 107)]
print(
    json.dumps(
        {
            "pairs": rows,
            "means": {
                key: mean(r[key] for r in rows) for key in rows[0] if key != "seed"
            },
        },
        indent=2,
    )
)

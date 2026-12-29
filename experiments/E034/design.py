"""Loss-blind selection of article-disjoint, intact training passages."""

import random

import numpy as np

from experiments.E032 import run as e32
from experiments.E033 import run as e33


def articles(rows):
    # Invert the preparation shuffle before assigning article boundaries.
    permutation = list(range(len(rows)))
    random.Random(123).shuffle(permutation)
    order = np.argsort(permutation)
    starts = rows[order, 0] == 8189
    if not starts[0] or np.any(
        (rows[order[1:], 0] != rows[order[:-1], -1]) & ~starts[1:]
    ):
        raise ValueError("Broken article chain")
    return np.cumsum(starts)[permutation]


def pool(rows):
    art = articles(rows)
    earlier = np.r_[
        e32.groups(rows).ravel(),
        e33.groups(rows, np.random.default_rng(e33.CONFIG["seed"])).ravel(),
    ]
    windows = np.ascontiguousarray(rows[:, :129])
    _, ids, count = np.unique(
        windows.view("V258").ravel(), return_index=True, return_counts=True
    )
    ids = np.setdiff1d(
        ids[(count == 1) & (ids >= 52016) & (rows[ids, 0] != 8189)], earlier
    )
    np.random.default_rng(3401).shuffle(ids)
    ids = ids[np.sort(np.unique(art[ids], return_index=True)[1])]
    return ids, art[ids]


def design(rows):
    ids, art = pool(rows)
    w = rows[ids, :129]
    common = np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:]
    freq = set(common.tolist())
    patterns = [e32.features(row, freq)[0] for row in w.tolist()]
    seen = np.zeros((len(w), 8192), dtype=bool)
    seen[np.arange(len(w))[:, None], w] = True
    common_seen = seen[:, common]
    norms = np.sqrt(common_seen.sum(1))
    seen[:, common] = False
    available = np.arange(len(ids)) >= 3000

    def match(i):
        possible = ~seen[:, seen[i]].any(axis=1)
        cos = common_seen[:, common_seen[i]].sum(axis=1) / np.maximum(
            1, norms * norms[i]
        )
        counts = np.bincount(w[i, 1:], minlength=8192)[common]
        shared = common_seen @ counts
        return possible, cos, shared

    for i in range(0, 3000, 2):
        a, b, c = match(i)
        d, e, f = match(i + 1)
        candidates = np.flatnonzero(
            available & a & d & (abs(b - e) <= 0.01) & (abs(c - f) <= 2)
        )
        if len(candidates) < 2:
            continue
        sim = np.array(
            [
                [e32.cosine(patterns[k], patterns[t]) for t in (i, i + 1)]
                for k in candidates
            ]
        )
        delta = sim[:, 0] - sim[:, 1]
        if delta.max() < 0.08 or delta.min() > -0.08:
            continue
        pair = [delta.argmax(), delta.argmin()]
        src = candidates[pair]
        available[src] = False
        idx = [*src, i, i + 1]
        yield {
            "rows": ids[idx].tolist(),
            "articles": art[idx].tolist(),
            "similarity": sim[pair].tolist(),
            "common": np.stack([b[src], e[src]], axis=1).tolist(),
            "shared": np.stack([c[src], f[src]], axis=1).tolist(),
        }

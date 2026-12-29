"""Loss-blind search for exact letter-pair crossovers."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from experiments.E032.run import cosine
from experiments.E035.design import alphabet, eligible, patterns

PRIOR = Path("results/E035/run1/probes.jsonl")


def pairs(row, letters):
    result = (set(), set())
    for p in pairwise(row):
        result[int(not letters.issuperset(p))].add(p)
    return result


def population(rows):
    ids, art = eligible(rows)
    used = {
        v
        for line in PRIOR.read_text().splitlines()
        for v in json.loads(line)["articles"]
    }
    idx = np.random.default_rng(3601).permutation(
        np.flatnonzero(~np.isin(art, list(used)))
    )
    return ids[idx], art[idx]


def edges(rows, n=1200):
    ids, _ = population(rows)
    w = rows[ids, :129]
    top = np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:]
    common = set(top.tolist())
    letters = alphabet()
    windows = w.tolist()
    pats = [patterns(row, common, letters) for row in windows]
    grams = [pairs(row, letters) for row in windows]
    seen = np.zeros((len(w), 8192), dtype=bool)
    seen[np.arange(len(w))[:, None], w] = True
    freq = seen[:, top]
    norms = np.sqrt(freq.sum(1))
    seen[:, top] = False
    rare = seen[:n].T.copy()
    counts = np.array(
        [np.bincount(row[1:], minlength=8192)[top] for row in w[:n]], dtype=np.int16
    )
    for s in range(n, len(w)):
        p = np.flatnonzero(~rare[seen[s]].any(axis=0))
        if len(p) < 2:
            continue
        overlap = (freq[p] & freq[s]).sum(1) / np.maximum(1, norms[p] * norms[s])
        shared = counts[p] @ freq[s]
        # Only pairs of common tokens can be shared.
        g = [[a for a in gram if common.issuperset(a)] for gram in grams[s]]
        scores = np.array(
            [
                [cosine(pats[s][k], pats[i][k]) for k in (0, 1)]
                + [sum(a in grams[i][k] for a in g[k]) for k in (0, 1)]
                for i in p
            ]
        )
        x, y = np.where(
            np.triu(
                (abs(overlap[:, None] - overlap) <= 0.01)
                & (abs(shared[:, None] - shared) <= 2),
                1,
            )
        )
        delta = scores[x] - scores[y]
        for j in np.flatnonzero(
            (abs(delta[:, 0]) <= 0.02)
            & (abs(delta[:, 1]) <= 0.02)
            & (delta[:, 3] == 0)
            & (delta[:, 2] != 0)
        ):
            a, b = (x[j], y[j]) if delta[j, 2] > 0 else (y[j], x[j])
            yield int(s), int(p[a]), int(p[b]), int(scores[a, 2]), int(scores[b, 2])


def choose(edges, gap, zero):
    used = set()
    pending = {}
    for s, x, y, hi, lo in edges:
        if hi - lo < gap or (zero and lo) or s in used or x in used or y in used:
            continue
        other = pending.get((y, x))
        if other is None or other in used:
            pending[x, y] = s
        elif other != s:
            used.update([s, other, x, y])
            yield [s, other, x, y]


def checks(windows, common, letters):
    rows = windows.tolist()
    pats = [patterns(row, common, letters) for row in rows]
    grams = [pairs(row, letters) for row in rows]
    values = {
        k: []
        for k in ("letter", "other", "common", "shared", "pairs", "nonletter_pairs")
    }
    for i, source in enumerate(rows[:2]):
        metrics = []
        for j, probe in enumerate(rows[2:], 2):
            if (set(source) & set(probe)) - common:
                raise ValueError("Shared uncommon token")
            metrics.append(
                [
                    cosine(pats[i][0], pats[j][0]),
                    cosine(pats[i][1], pats[j][1]),
                    cosine(set(source) & common, set(probe) & common),
                    sum(t in source for t in probe[1:]),
                    len(grams[i][0] & grams[j][0]),
                    len(grams[i][1] & grams[j][1]),
                ]
            )
        for key, pair in zip(values, zip(*metrics), strict=True):
            values[key].append(list(pair))
        if (
            any(
                abs(metrics[0][j] - metrics[1][j]) > limit
                for j, limit in enumerate([0.02, 0.02, 0.01, 2])
            )
            or metrics[0][5] != metrics[1][5]
        ):
            raise ValueError("Unbalanced crossover")
        if metrics[i][4] < 1 or metrics[1 - i][4] != 0:
            raise ValueError("Invalid letter-pair contrast")
    return values


def completion_mask(windows, letters):
    # Both updates are evaluated on exactly the same probe positions.
    rows = windows.tolist()
    union = pairs(rows[0], letters)[0] | pairs(rows[1], letters)[0]
    return np.array([[p in union for p in pairwise(row)] for row in rows[2:]])


def design(rows):
    ids, art = population(rows)
    for idx in choose(edges(rows), 1, True):
        yield {"rows": ids[idx].tolist(), "articles": art[idx].tolist()}

"""Find intact crossovers with zero exact adjacent pair overlap, without scoring."""

import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from experiments.E032.run import cosine
from experiments.E034.design import pool
from sample_efficiency.data import DATA, read

PRIOR = Path("results/E034/run1/probes.jsonl")


def alphabet():
    vocab = read(DATA / "tokenizer.json")["model"]["vocab"]
    return {
        i
        for t, i in vocab.items()
        if (s := t.removeprefix("Ġ")).isascii() and s.isalpha()
    }


def patterns(row, common, letters):
    result = (set(), set())
    for triple in zip(row, row[1:], row[2:]):
        p = tuple(t if t in common else -1 for t in triple)
        if -1 in p and p != (-1, -1, -1):
            result[int(not letters.issuperset(triple))].add(p)
    return result


def exclusions(row, common):
    return (set(row) - common) | set(pairwise(row))


def eligible(rows):
    ids, art = pool(rows)
    used = {
        a
        for line in PRIOR.read_text().splitlines()
        for a in json.loads(line)["articles"]
    }
    idx = np.random.default_rng(3501).permutation(
        np.flatnonzero(~np.isin(art, list(used)))
    )
    return ids[idx], art[idx]


def design(rows, n=3000, gap=0.08, format_limit=0.02):
    ids, art = eligible(rows)
    w = rows[ids, :129]
    top = np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:]
    common = set(top.tolist())
    letters = alphabet()
    windows = w.tolist()
    pats = [patterns(row, common, letters) for row in windows]
    seen = np.zeros((len(w), 8192), dtype=bool)
    seen[np.arange(len(w))[:, None], w] = True
    freq = seen[:, top]
    norms = np.sqrt(freq.sum(1))
    counts = np.array(
        [np.bincount(row[1:], minlength=8192)[top] for row in w[:n]], dtype=np.int16
    )
    # A bit for every probe with a forbidden token or bigram.
    blocked = defaultdict(int)
    for i, probe in enumerate(windows[:n]):
        for key in exclusions(probe, common):
            blocked[key] |= 1 << i
    pending = {}
    used = set()
    taken = 0
    for s in range(n, len(w)):
        bad = taken
        for key in exclusions(windows[s], common):
            bad |= blocked.get(key, 0)
        candidates = np.flatnonzero(
            np.unpackbits(
                np.frombuffer(bad.to_bytes((n + 7) // 8, "little"), dtype=np.uint8),
                bitorder="little",
            )[:n]
            == 0
        )
        if len(candidates) < 2:
            continue
        overlap = (freq[candidates] & freq[s]).sum(1) / np.maximum(
            1, norms[candidates] * norms[s]
        )
        shared = counts[candidates] @ freq[s]
        x, y = np.where(
            np.triu(
                (abs(overlap[:, None] - overlap) <= 0.01)
                & (abs(shared[:, None] - shared) <= 2),
                1,
            )
        )
        if not len(x):
            continue
        scores = np.zeros((len(candidates), 2))
        for i in np.unique(np.r_[x, y]):
            scores[i] = [cosine(a, b) for a, b in zip(pats[s], pats[candidates[i]])]
        delta = scores[x] - scores[y]
        for j in np.flatnonzero(
            (abs(delta[:, 0]) >= gap) & (abs(delta[:, 1]) <= format_limit)
        ):
            a, b = int(x[j]), int(y[j])
            if delta[j, 0] < 0:
                a, b = b, a
            u, v = int(candidates[a]), int(candidates[b])
            other = pending.get((v, u))
            if other is None or other in used:
                pending[u, v] = s
                continue
            used.update([s, other])
            taken |= (1 << u) | (1 << v)
            idx = [s, other, u, v]
            yield {"rows": ids[idx].tolist(), "articles": art[idx].tolist()}
            break


def checks(windows, common, letters):
    rows = windows.tolist()
    pats = [patterns(row, common, letters) for row in rows]
    values = {k: [] for k in ("letter", "other", "common", "shared")}
    for i, source in enumerate(rows[:2]):
        metrics = []
        for j, probe in enumerate(rows[2:], 2):
            if (set(source) & set(probe)) - common or set(pairwise(source)) & set(
                pairwise(probe)
            ):
                raise ValueError("Shared uncommon token or bigram")
            metrics.append(
                [
                    cosine(pats[i][0], pats[j][0]),
                    cosine(pats[i][1], pats[j][1]),
                    cosine(set(source) & common, set(probe) & common),
                    sum(t in source for t in probe[1:]),
                ]
            )
        for key, pair in zip(values, zip(*metrics), strict=True):
            values[key].append(list(pair))
        if metrics[i][0] - metrics[1 - i][0] < 0.08 or any(
            abs(metrics[0][j] - metrics[1][j]) > limit
            for j, limit in enumerate([0.02, 0.01, 2], 1)
        ):
            raise ValueError("Unbalanced crossover")
    return values

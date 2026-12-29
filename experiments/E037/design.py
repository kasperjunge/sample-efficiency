"""Loss-blind selection of frequency-balanced source pairs and intact probes."""

import json
import tomllib
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from experiments.E036.design import alphabet, population
from experiments.reviews.E032_E036 import vocab
from sample_efficiency.data import sha

CONFIG = tomllib.loads(Path(__file__).with_name("config.toml").read_text())


def positions(x, a, b, p, q):
    focus = [i for i, t in enumerate(pairwise(x)) if t == (p, q)]
    other = [
        i
        for i, (u, v) in enumerate(pairwise(x))
        if v == q and (u, v) not in a and (u, v) not in b
    ]
    return focus, other


def design(rows):
    hashes = {
        name: d
        for d, name in map(
            str.split, Path("researchbook/results.sha256").read_text().splitlines()
        )
    }
    for n in (34, 35, 36):
        path = Path(f"results/E0{n}/run1/probes.jsonl")
        if sha(path) != hashes[str(path)]:
            raise ValueError("Prior trace mismatch")
    used = {
        a
        for line in path.read_text().splitlines()
        for a in json.loads(line)["articles"]
    }
    ids, art = population(rows)
    idx = np.random.default_rng(CONFIG["seed"]).permutation(
        np.flatnonzero(~np.isin(art, list(used)))
    )
    ids, art = ids[idx], art[idx]
    w = rows[ids, :129].tolist()
    letters = alphabet()
    articles = {k for k, v in vocab().items() if v in (b" the", b" a")}
    counts = [Counter(x) for x in w]
    pairs = [Counter(pairwise(x)) for x in w]
    bypair = defaultdict(list)
    bytoken = defaultdict(list)
    for i, x in enumerate(w):
        for t in counts[i]:
            if t not in (x[0], x[-1]):
                bytoken[t, counts[i][t]].append(i)
        for p, q in pairs[i]:
            if pairs[i][p, q] == 1 and not {p, q}.intersection((x[0], x[-1])):
                bypair[p, q].append(i)
    taken = set()
    for article in (False, True):
        total = 0
        for i, x in enumerate(w):
            if i in taken:
                continue
            taken.add(i)
            found = False
            for p, q in pairs[i]:
                if (
                    p == q
                    or p not in letters
                    or q not in letters
                    or (q in articles) != article
                    or counts[i][q] < 2
                ):
                    continue
                if not any(v == q and u != p for u, v in pairs[i]):
                    continue
                found = False
                for a in bypair[p, q]:
                    if a in taken:
                        continue
                    for b in bytoken[q, counts[a][q]]:
                        if (
                            b in taken
                            or (p, q) in pairs[b]
                            or counts[b][p] != counts[a][p]
                            or p in (w[b][0], w[b][-1])
                        ):
                            continue
                        f, o = positions(x, pairs[a], pairs[b], p, q)
                        if not o:
                            continue
                        yield {
                            "rows": ids[[a, b, i]].tolist(),
                            "articles": art[[a, b, i]].tolist(),
                            "pair": [p, q],
                            "counts": [counts[a][p], counts[a][q]],
                            "article": article,
                            "focus": f,
                            "other": o,
                        }
                        taken.update([a, b])
                        total += 1
                        found = True
                        break
                    if found:
                        break
                if found:
                    break
            if not found:
                taken.remove(i)
            if total == CONFIG["per_panel"]:
                break

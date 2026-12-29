"""Exploratory composition checks on the full E036 trace and the E032 matching panel."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.E034.design import articles
from experiments.E036.design import alphabet, completion_mask
from experiments.reviews.E032_E036 import effect, vocab
from sample_efficiency.data import dataset


def records(n):
    return list(
        map(
            json.loads,
            Path(f"results/E0{n}/run1/probes.jsonl").read_text().splitlines(),
        )
    )


def main():
    rows, _ = dataset("train")
    ids = articles(rows)
    for n in (32, 33):
        a = np.array([ids[r["rows"]] for r in records(n)])
        print(n, "same article as first row", (a[:, 1:] == a[:, 0:1]).sum(0))
    table = vocab()
    letters = alphabet()
    category = Counter()
    pairs = Counter()
    endings = Counter()
    groups = {}
    the = next(i for i, v in table.items() if v == b" the")
    counts = {"fewer": [], "equal": [], "more": []}
    for r in records(36):
        w = rows[r["rows"], :129]
        mask = completion_mask(w, letters)
        targets = []
        for p, m in zip(w[2:], mask, strict=True):
            for t in np.flatnonzero(m) + 1:
                a, b = table[p[t - 1]], table[p[t]]
                pairs[a, b] += 1
                targets.append(b)
                endings[b] += 1
                category[
                    (
                        a.startswith(b" "),
                        b.startswith(b" "),
                        t == 128 or table[p[t + 1]].startswith(b" "),
                    )
                ] += 1
        key = (
            "only the"
            if set(targets) == {b" the"}
            else ("no the" if b" the" not in targets else "mixed")
        )
        if key == "only the":
            freq = (w[:2, 1:] == the).sum(1)
            for i in range(2):
                k = (
                    "fewer"
                    if freq[i] < freq[1 - i]
                    else "more"
                    if freq[i] > freq[1 - i]
                    else "equal"
                )
                counts[k].append(
                    r["updates"][i]["completion"][i]
                    - r["updates"][1 - i]["completion"][i]
                )
            groups.setdefault(
                "balanced" if freq[0] == freq[1] else "unequal", []
            ).append(effect(r, "completion"))
        groups.setdefault(key, []).append(effect(r, "completion"))
    print("pair types", len(pairs), pairs.most_common(10))
    print("endings", endings.most_common(12), "boundaries", category)
    for k, g in (groups | counts).items():
        print(k, len(g), round(np.mean(g) * 1e6, 2), sum(x > 0 for x in g))


if __name__ == "__main__":
    main()

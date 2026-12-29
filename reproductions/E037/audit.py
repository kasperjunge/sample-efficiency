"""Reconstruct counts, masks and longer matches independently."""

import numpy as np

from experiments.E034.design import articles
from sample_efficiency.data import dataset

from .verify import metrics, read

rows, _ = dataset("train")
art = articles(rows)
effects = []
for r in read():
    assert art[r["rows"]].tolist() == r["articles"]
    a, b, x = rows[r["rows"], :129]
    p, q = r["pair"]
    for s, k in [(a, 1), (b, 0)]:
        for z in [s[1:], s[:-1]]:
            assert [int((z == i).sum()) for i in [p, q]] == r["counts"]
        assert ((s[:-1] == p) & (s[1:] == q)).sum() == k
    f = np.flatnonzero((x[:-1] == p) & (x[1:] == q))
    seen = np.concatenate([s[:-1][s[1:] == q] for s in [a, b]])
    o = np.flatnonzero((x[1:] == q) & ~np.isin(x[:-1], seen))
    assert f.tolist() == r["focus"] and o.tolist() == r["other"]
    j = np.flatnonzero((a[:-1] == p) & (a[1:] == q))[0]
    if min(f) > 0 and all(x[t - 1] != a[j - 1] for t in f):
        effects.append(metrics(r)[0])
print(len(effects), np.mean(effects) * 1e6, sum(x > 0 for x in effects))

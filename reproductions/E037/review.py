"""Run with python -m reproductions.E037.review from project root."""

import numpy as np

from experiments.E037.design import vocab
from sample_efficiency.data import dataset

from .verify import metrics, read

rows, _ = dataset("train")
v = vocab()
data = read()
d = np.array([metrics(r)[0] for r in data])
rng = np.random.default_rng(3703)
for i in [
    *rng.choice(128, 3, replace=False),
    *(128 + rng.choice(128, 3, replace=False)),
    np.argmin(abs(d - np.median(d))),
    d.argmax(),
    d.argmin(),
]:
    r = data[i]
    p, q = r["pair"]

    def decode(x):
        return b"".join(v.get(a, b"?") for a in x).decode(errors="replace")

    a, b, x = rows[r["rows"], :129]
    print(i, decode([p, q]), round(d[i] * 1e6), r["counts"])
    for s in (a, b):
        t = (
            next(j for j in range(128) if s[j] == p and s[j + 1] == q)
            if s is a
            else list(s).index(q) - 1
        )
        print(decode(s[max(0, t - 4) : t + 4]))
    for j, t in enumerate(r["focus"] + r["other"]):
        print(
            t,
            decode(x[max(0, t - 4) : t + 4]),
            np.round(
                np.exp(
                    -np.array([r["before"][j], *[u["after"][j] for u in r["updates"]]])
                )
                * 100,
                5,
            ),
            [decode([z[0][j][0]]) for z in r["tops"]],
            decode(r["tops"][0][0][j][1:]),
        )

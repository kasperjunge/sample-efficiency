"""Audit E019 target masses independently and reconstruct the BPB ledger."""

import json
from collections import defaultdict

import numpy as np

data = np.load("results/E019.npz")
h, k, r, rs, s, ss = data["cache"].transpose(2, 0, 1)
sizes = data["sizes"]
rows = np.fromfile(".runs/E005/validation.rows", dtype="<u2").reshape(525, 513)
content = sizes > 0
assert np.array_equal(content, rows[:, 1:] < 8189)
assert sizes.sum() == 1085549
assert np.all((data["cache"][:, :, 2:] >= 0) & (data["cache"][:, :, 2:] <= 1 + 1e-12))
assert np.all((r > 0) == (rs > 0)) and np.all((s == 0) | (r > 0))
for i, row in enumerate(rows.tolist()):
    counts = defaultdict(float)
    followers = defaultdict(list)
    history = []
    total = 0.0
    for t, x in enumerate(row[:-1]):
        if x >= 8189:
            counts.clear()
            followers.clear()
            history = []
            total = 0.0
        else:
            for n in range(1, min(4, len(history)) + 1):
                followers[tuple(history[-n:])].append(x)
            history.append(x)
            weight = 2 ** (len(history) / 64)
            total += weight
            counts[x] += weight
        assert h[i, t] == len(history)
        y = row[t + 1]
        assert abs(r[i, t] - (counts[y] / total if total else 0)) < 1e-12
        for n in range(min(4, len(history)), 0, -1):
            values = followers.get(tuple(history[-n:]))
            if values:
                assert k[i, t] == n and s[i, t] == values.count(y) / len(values)
                break
        else:
            assert k[i, t] == s[i, t] == 0
seen = r > 0


def ledger(nll, prob, active):
    mixed = np.where(active, 0.95 * np.exp(-nll) + 0.05 * prob, np.exp(-nll))
    gain = np.where(content, (nll + np.log(mixed)) / np.log(2), 0) / sizes.sum()
    gain[~active] = 0
    net = gain.sum()
    assert (
        abs(
            net
            - (nll[content].sum() / np.log(2) + np.log2(mixed[content]).sum())
            / sizes.sum()
        )
        < 1e-10
    )
    return {
        "bpb": -np.log2(mixed[content]).sum() / sizes.sum(),
        "net": net,
        "positive": gain[gain > 0].sum(),
        "negative": gain[gain < 0].sum(),
        "seen": gain[seen].sum(),
        "absent": gain[~seen].sum(),
        "active": int((active & content).sum()),
        "rows_won": int((gain.sum(axis=1) > 0).sum()),
        "by_suffix_length": [gain[k == n].sum() for n in range(5)],
    }


summary = {}
for seed in ("42", "43"):
    nll = data[seed]
    d = {"base": nll[content].sum() / np.log(2) / sizes.sum()}
    for name, p, control, active in (
        ("recency", r, rs, h > 0),
        ("suffix", s, ss, k > 0),
    ):
        d[name] = ledger(nll, p, active)
        d[name + "_shuffle"] = ledger(nll, control, active)
        d[name]["pass"] = bool(
            d[name]["net"] >= 0.003 and d[name]["net"] > d[name + "_shuffle"]["net"]
        )
    summary[seed] = d
summary["passed"] = [
    name
    for name in ("recency", "suffix")
    if all(summary[i][name]["pass"] for i in ("42", "43"))
]
print(json.dumps(summary, indent=2))

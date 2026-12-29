"""Recompute E027 or E028 decisions and summarize exploratory repeated word completions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from word_repeats import fixed, tables, words

root = Path("results")


def read(exp):
    return json.loads((root / (exp + ".json")).read_text())


parser = argparse.ArgumentParser()
parser.add_argument("--consolidate", action="store_true")
consolidate = parser.parse_args().consolidate
experiment = "E028" if consolidate else "E027"
seed = "42" if consolidate else "43"
run = read(experiment)
prior = read("E024" if consolidate else "E025")
a = read("E023")[seed]["frozen"]["identity"]
m = (prior["C"]["identity"] + run["C"]["identity"]) / 2
e = abs(prior["C"]["identity"] - run["C"]["identity"])
summary = {"mean_C": m, "drift": e, "baseline_identity": a}
cache = np.load(root / "E019.npz")
k, q = cache["cache"][:, :, 1], cache["cache"][:, :, 4]
raw = {"A": cache[seed]}
for arm in "CKU" if consolidate else "CRK":
    row = run[arm]
    raw[arm] = np.load(root / f"{experiment}-{arm}.npy").astype(float)
    assert abs(raw[arm].sum() / np.log(2) / 1085549 - row["overall"]) < 1e-8
    assert abs(fixed(raw[arm], k, q).sum() / np.log(2) / 1085549 - row["fixed"]) < 1e-7
    assert row["absent_weight"] == 1
    if arm == "U":
        assert row["other_weight"] == 1
        assert row["copyable_weight"] == float(np.float32(0.4))
        expected = 1 - run["copyable"] * (1 - row["copyable_weight"])
    else:
        expected = run["C"]["mean_weight"]
    assert abs(row["mean_weight"] - expected) < 1e-10
    if arm == "K":
        assert abs(row["copyable_weight"] - run["C"]["copyable_weight"]) < 1e-10
    logs = np.loadtxt(root / f"{experiment}-{arm}.log", skiprows=1)
    assert logs.shape == (3251, 4) and np.isfinite(logs).all()
    if arm == "C":
        continue
    gap = row["identity"] - m
    rho = (a - row["identity"]) / (a - m) if a > m else None
    outcome = "mixed"
    if e > 0.003 or rho is None:
        outcome = "inconclusive"
    elif rho >= 0.7 and abs(gap) <= max(0.002, 2 * e):
        outcome = "retained"
    elif rho <= 0.3 and gap > max(0.004, 2 * e):
        outcome = "lost"
    summary[arm] = {
        "gap": gap,
        "retention": rho,
        "outcome": outcome,
        "seen_minus_D": row["seen"] - prior["D"]["seen"],
    }

rows = np.fromfile(".runs/E005/validation.rows", dtype="<u2").reshape(525, 513)
alpha, space, _ = tables()
groups = defaultdict(list)
for i, r in enumerate(rows):
    assert (r[1:] < 8189).all()
    for w in words(r, alpha, space):
        if len(w) >= 2 and w[0] >= 1:
            groups[i, tuple(r[list(w)])].append([j - 1 for j in w[1:]])
pairs = [(i, v) for (i, key), v in groups.items() if len(v) > 1]
assert len(pairs) == 4366
for arm, loss in raw.items():
    first, later = np.mean(
        [
            (loss[i, v[0]].sum(), np.mean([loss[i, j].sum() for j in v[1:]]))
            for i, v in pairs
        ],
        axis=0,
    )
    summary.setdefault(arm, {})["continuation_nats"] = [float(first), float(later)]
print(json.dumps(summary, indent=2))

"""Standard library check of the E035 crossover and target accounting."""

import json
from pathlib import Path
from statistics import fmean

TRACE = Path("results/E035/run1/probes.jsonl")
SUBSETS = ("frequent", "uncommon", "nonletter")


def read():
    records = list(map(json.loads, TRACE.read_text().splitlines()))
    if len(records) != 192 or any(
        len({v for r in records for v in r[k]}) != 768 for k in ("articles", "rows")
    ):
        raise ValueError("Incomplete or overlapping groups")
    if sum(u["self"] > 0 for r in records for u in r["updates"]) < 0.95 * 384:
        raise ValueError("Self check failed")
    for r in records:
        a, b = r["letter"]
        if min(a[0] - a[1], b[1] - b[0]) < 0.08:
            raise ValueError("Pattern gap too small")
        for key, limit in [("common", 0.01), ("shared", 2), ("other", 0.02)]:
            if any(abs(x - y) > limit for x, y in r[key]):
                raise ValueError("Poor match")
        for j in range(2):
            counts = [r["counts"][key][j] for key in SUBSETS]
            if sum(counts) != 128:
                raise ValueError("Missing targets")
            for u in r["updates"]:
                total = sum(
                    n * u[k][j] for n, k in zip(counts, SUBSETS, strict=True) if n
                )
                if abs(total - 128 * u["all"][j]) > 1e-10:
                    raise ValueError("Inconsistent target partition")
    return records


def contrast(r, key="all"):
    a, b = (u[key] for u in r["updates"])
    if None in a + b:
        return None
    return (a[0] - a[1] + b[1] - b[0]) / 2


if __name__ == "__main__":
    result = {"paired_gain": fmean(contrast(r) for r in read())}
    Path("result.json").write_text(json.dumps(result, allow_nan=False))

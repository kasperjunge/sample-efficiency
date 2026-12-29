"""Standard library verification of the signed crossover effect."""

import json
from pathlib import Path
from statistics import fmean

TRACE = Path("results/E034/run1/probes.jsonl")


def read():
    records = list(map(json.loads, TRACE.read_text().splitlines()))
    if len(records) != 128 or any(
        len({v for r in records for v in r[k]}) != 512 for k in ("articles", "rows")
    ):
        raise ValueError("Incomplete or overlapping groups")
    for r in records:
        a, b = r["similarity"]
        if min(a[0] - a[1], b[1] - b[0]) < 0.08:
            raise ValueError("Pattern gap too small")
        for key, limit in [("common", 0.01), ("shared", 2)]:
            if any(abs(x - y) > limit for x, y in r[key]):
                raise ValueError("Poor match")
        for u in r["updates"]:
            for j, n in enumerate(r["common_counts"]):
                if u["common"] is not None and u["uncommon"] is not None:
                    error = (
                        n * u["common"][j]
                        + (128 - n) * u["uncommon"][j]
                        - 128 * u["all"][j]
                    )
                    if abs(error) > 1e-10:
                        raise ValueError("Inconsistent target partition")
    return records


def contrast(r, key="all"):
    a, b = (u[key] for u in r["updates"])
    if a is None or b is None:
        return None
    return (a[0] - a[1] + b[1] - b[0]) / 2


if __name__ == "__main__":
    result = {"paired_gain": fmean(contrast(r) for r in read())}
    Path("result.json").write_text(json.dumps(result, allow_nan=False))

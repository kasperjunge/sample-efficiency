"""Standard-library audit of the paired point estimate, without a model."""

import itertools
import json
from pathlib import Path
from statistics import fmean

TRACE = Path("results/E033/run1/probes.jsonl")


def read():
    rows = [json.loads(line) for line in TRACE.read_text().splitlines()]
    if len(rows) != 192 or len({i for r in rows for i in r["rows"]}) != 576:
        raise ValueError("Incomplete or overlapping groups")
    for r in rows:
        for order in r["orders"]:
            if (
                sorted(order) != list(range(32))
                or order[0] == 0
                or any(y == x + 1 for x, y in itertools.pairwise(order))
            ):
                raise ValueError("Invalid block permutation")
        (ax, ay), (bx, by) = r["similarity"]
        if not (ax > ay and by > bx):
            raise ValueError("Invalid alignment")
    return rows


def paired(r, key="all"):
    a, b = r["updates"]
    if a[key] is None or b[key] is None:
        return None
    ax, ay = a[key]
    bx, by = b[key]
    return (ax - ay + by - bx) / 2


if __name__ == "__main__":
    result = {"paired_gain": fmean(paired(r) for r in read())}
    Path("result.json").write_text(json.dumps(result, allow_nan=False))

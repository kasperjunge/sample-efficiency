"""Standard library check of the E036 crossover and target accounting."""

import json
from pathlib import Path
from statistics import fmean

TRACE = Path("results/E036/run1/probes.jsonl")
SUBSETS = ("frequent", "uncommon", "nonletter")


def read():
    records = list(map(json.loads, TRACE.read_text().splitlines()))
    if len(records) != 256 or any(
        len({v for r in records for v in r[k]}) != 1024 for k in ("articles", "rows")
    ):
        raise ValueError("Incomplete or overlapping groups")
    if sum(u["self"] > 0 for r in records for u in r["updates"]) < 0.95 * 512:
        raise ValueError("Self check failed")
    for r in records:
        a, b = r["pairs"]
        if min(a[0], b[1]) < 1 or a[1] != 0 or b[0] != 0:
            raise ValueError("No crossover")
        for key, limit in [
            ("letter", 0.02),
            ("other", 0.02),
            ("common", 0.01),
            ("shared", 2),
            ("nonletter_pairs", 0),
        ]:
            if any(abs(x - y) > limit for x, y in r[key]):
                raise ValueError("Poor match")
        for j in range(2):
            for keys in [SUBSETS, ("completion", "remaining")]:
                counts = [r["counts"][key][j] for key in keys]
                if sum(counts) != 128 or r["counts"]["completion"][j] < 1:
                    raise ValueError("Missing targets")
                for u in r["updates"]:
                    total = sum(
                        n * u[k][j] for n, k in zip(counts, keys, strict=True) if n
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

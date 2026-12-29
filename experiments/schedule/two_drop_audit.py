"""Recompute E015 paired contrasts and both predictions from the logged rates."""

import json
import math
from pathlib import Path


def trace(study, arm):
    rows = [
        list(map(float, s.split()))
        for s in Path(f"results/{study}-{arm}.log").read_text().splitlines()
        if s and s[0].isdigit()
    ]
    assert [r[0] for r in rows] == list(range(2602, 3252))
    assert all(math.isfinite(r[2]) and r[3] > 0 for r in rows)
    assert abs(rows[0][2] - 3.879472971) < 1e-6
    return [r[1] for r in rows]


def raw(study, arm):
    data = [
        json.loads(s) for s in Path(f"results/{study}.jsonl").read_text().splitlines()
    ]
    meta, score = data[:2]
    assert meta["arm"] == arm and meta["mode"] == "raw"
    assert score["split"] == "validation" and score["targets"] == 268800
    assert score["step"] == 3251
    return {k: score[k] for k in ("nll", "content_bits_per_byte")}


def area(tail, power):
    prev = 0.0003 / (15481 * 0.02)
    momentum = 0.0
    total = 0.0
    for rate in [0.0003 * min(1, i / (15481 * 0.02)) for i in range(1, 2602)] + tail:
        momentum = 0.995 * momentum + prev - rate
        total += momentum * (rate / 0.0003) ** power
        prev = rate
    return total


linear = trace("E010", "cooldown")
two = trace("E015", "two_drop")
assert two == [0.0003] * 149 + [0.000165] * 351 + [0.00003] * 150
assert linear[-1] == two[-1]
assert abs(math.fsum(linear) - math.fsum(two)) < 1e-12
first = raw("E010", "cooldown")
second = raw("E015", "two_drop")
gap = {k: second[k] - first[k] for k in first}
assert all(math.isfinite(v) for v in gap.values())
predictions = {str(p): area(linear, p) - area(two, p) for p in (0, 0.5)}
grid = json.loads(Path("results/proposed-pair.json").read_text())
design = next(x for x in grid if x["first_drop"] == 150)
for k, v in predictions.items():
    assert abs(v - design["area_linear_minus_candidate"][k][1]) < 1e-11
print(
    json.dumps(
        {
            "linear": first,
            "two_drop": second,
            "two_minus_linear": gap,
            "tail_rate_sum": math.fsum(two),
            "area_linear_minus_two": predictions,
        },
        indent=2,
    )
)

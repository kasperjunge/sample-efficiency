"""Retrospective ordering under Tissue et al. (2025), section 3 and Eq. 10."""

import itertools
import json
import math
from pathlib import Path


def tail(arm):
    lines = Path(f"results/E010-{arm}.log").read_text().splitlines()
    data = [s.split() for s in lines if s[0].isdigit()]
    assert [int(r[0]) for r in data] == list(range(2602, 3252))
    return [float(r[1]) for r in data]


def response(rates, decay, exponent):
    momentum = 0.0
    terms = []
    for old, new in itertools.pairwise(rates):
        momentum = momentum * decay + old - new
        # Dividing by peak multiplies both areas by the same positive factor.
        terms.append(momentum * (new / 0.0003) ** exponent)
    return math.fsum(terms)


def closed_form(rates, decay):
    return math.fsum(
        (old - new) * (1 - decay ** (len(rates) - i)) / (1 - decay)
        for i, (old, new) in enumerate(itertools.pairwise(rates), 1)
    )


warm = [0.0003 * min(i / (15481 * 0.02), 1) for i in range(1, 2602)]
paths = {a: warm + tail(a) for a in ("cooldown", "step")}
assert abs(math.fsum(paths["cooldown"]) - math.fsum(paths["step"])) < 1e-12
data = [json.loads(s) for s in Path("results/E010.jsonl").read_text().splitlines()]
nll = {
    h["arm"]: row["nll"]
    for h, row in zip(data[::2], data[1::2], strict=True)
    if h["arm"] in paths and h["mode"] == "raw"
}
tests = []
for decay in (0.99, 0.995, 0.999):
    for power in (0, 0.1, 0.5, 1):
        areas = {a: response(seq, decay, power) for a, seq in paths.items()}
        if power == 0:
            for a, seq in paths.items():
                assert abs(areas[a] - closed_form(seq, decay)) < 1e-11
        tests.append(
            {
                "decay": decay,
                "exponent": power,
                "area_linear_minus_step": areas["cooldown"] - areas["step"],
                "implied_lower_loss": max(areas, key=areas.get),
            }
        )
print(json.dumps({"observed_nll": nll, "tests": tests}, indent=2))

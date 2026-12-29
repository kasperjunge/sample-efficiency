"""Design only. Compare rate profiles without new training or fitted losses."""

import itertools
import json
import math

PEAK = 0.0003
FLOOR = 0.00003


def area(rates, decay, exponent):
    m = 0.0
    total = 0.0
    for old, new in itertools.pairwise(rates):
        m = decay * m + (old - new)
        total += m * (new / PEAK) ** exponent
    return total


prefix = [PEAK * min(1.0, s / (15481 * 0.02)) for s in range(1, 2602)]
linear = [FLOOR + (PEAK - FLOOR) * (650 - j) / 650 for j in range(1, 651)]
reports = []
for k in (50, 100, 150, 163, 200, 215, 250, 275, 300):
    candidate = [PEAK] * (k - 1) + [(PEAK + FLOOR) / 2] * (651 - 2 * k) + [FLOOR] * k
    assert len(candidate) == 650 and candidate[-1] == linear[-1]
    assert abs(math.fsum(candidate) - math.fsum(linear)) < 1e-14
    gaps = {
        str(power): [
            area(prefix + linear, decay, power) - area(prefix + candidate, decay, power)
            for decay in (0.99, 0.995, 0.999)
        ]
        for power in (0, 0.1, 0.5, 1)
    }
    reports.append(
        {
            "first_drop": k,
            "area_linear_minus_candidate": gaps,
            "all_opposed": max(gaps["0"]) < 0
            and min(min(gaps[str(p)]) for p in (0.1, 0.5, 1)) > 0,
        }
    )
print(json.dumps(reports, indent=2))

"""Recompute within-trajectory contrasts. Positive gains favor the first named choice."""

import json
from pathlib import Path


def read(name):
    return json.loads(Path("results", name).read_text())


def age(alpha, spacing):
    return alpha * sum(range(6)) * spacing / 6


assert age(0.5, 100) == age(1, 50) == 125
assert age(0.25, 100) == age(0.5, 50) == 62.5
s = read("E011-summary.json")["cooldown"]
r = read("E010-summary.json")["cooldown"]
lines = [
    json.loads(line) for line in Path("results/E012.jsonl").read_text().splitlines()
]
assert len(lines) == 4
base = s["raw"]
half = s["long_half"]
full = s["long_full"]
c = 2 * (base + full - 2 * half)
b = full - base - c
extra = {}
for meta, row in zip(lines[::2], lines[1::2], strict=True):
    assert (
        row["step"] == 3251
        and row["split"] == "validation"
        and row["targets"] == 268800
    )
    alpha = float(meta["mode"].split("_")[1])
    fit = base + b * alpha + c * alpha**2
    measured = row["content_bits_per_byte"]
    extra[alpha] = {
        "measured": measured,
        "quadratic": fit,
        "abs_error": abs(fit - measured),
    }
assert set(extra) == {0.25, 0.75}
q = extra[0.25]["measured"]
print(
    json.dumps(
        {
            "extra": extra,
            "long_half_gain_at_age_125_seed42": r["short_full"] - r["long_half"],
            "long_half_gain_at_age_125_seed43": s["short_full"] - half,
            "long_quarter_gain_at_age_62.5_seed43": s["short_half"] - q,
            "long_quarter_gain_over_long_half": half - q,
        },
        indent=2,
    )
)

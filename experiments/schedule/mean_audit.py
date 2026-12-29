"""Audit the rate-matched control separately from the original pair."""

import json
import math
from pathlib import Path

from audit import updates

flat = updates("mean", 2602, 3251)
gradual = updates("cooldown", 2602, 3251)
sums = [math.fsum(item["lr"] for item in rows) for rows in [flat, gradual]]
assert math.isclose(*sums, abs_tol=1e-12)
assert (
    Path("results/E008-fork.log").read_text().splitlines()[0]
    == Path("results/E005-fork.log").read_text().splitlines()[0]
)
scores = json.loads(Path("results/E005-summary.json").read_text())["scores"]
for line in Path("results/E008-fork.log").read_text().splitlines():
    if line.startswith("score "):
        _, arm, mode = line.split()
        assert arm == "mean"
    if line.startswith("{"):
        row = json.loads(line)
        assert (
            row["step"] == 3251
            and row["split"] == "validation"
            and row["targets"] == 268800
        )
        scores["mean_" + mode] = row["content_bits_per_byte"]
assert len(scores) == 6
print(
    json.dumps(
        {
            "scores": scores,
            "flat_and_gradual_rate_sums": sums,
            "gain_over_full_rate": scores["constant_raw"] - scores["mean_raw"],
            "additional_gain_from_cooldown": scores["mean_raw"]
            - scores["cooldown_raw"],
            "average_gain": scores["mean_raw"] - scores["mean_average"],
        },
        indent=2,
    )
)

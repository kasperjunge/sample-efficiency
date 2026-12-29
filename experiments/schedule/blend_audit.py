"""Audit step and LR traces and compare validation endpoints without picking a winner."""

import json
import math
import sys
from pathlib import Path


def audit(study, arms):
    numbers = {}
    for arm in arms:
        rates = []
        first = 1 if study == "E011" else 2602
        for line in Path(f"results/{study}-{arm}.log").read_text().splitlines():
            if not line[0].isdigit():
                continue
            step, lr, loss, speed = map(float, line.split())
            assert step == first + len(rates) and math.isfinite(loss) and speed > 0
            j = step - 2601
            if j <= 0:
                target = 0.0003 * min(1, step / (15481 * 0.02))
            else:
                target = {
                    "cooldown": 0.00003 + 0.00027 * (650 - j) / 650,
                    "step": 0.0003 if j <= 324 else 0.000165 if j == 325 else 0.00003,
                    "constant": 0.0003,
                }[arm]
            assert abs(lr - target) < 1e-14
            if step == 2602 and study == "E010":
                assert abs(loss - 3.879472971) < 1e-6
            rates.append(lr)
        assert len(rates) == 3252 - first
        numbers[arm] = {"updates": len(rates), "tail_rate_sum": math.fsum(rates[-650:])}
    records = [
        json.loads(line)
        for line in Path(f"results/{study}.jsonl").read_text().splitlines()
    ]
    assert len(records) == len(arms) * 10
    for meta, stats in zip(records[::2], records[1::2], strict=True):
        assert (
            stats["step"] == 3251
            and stats["split"] == "validation"
            and stats["targets"] == 268800
        )
        d = numbers[meta["arm"]]
        assert meta["mode"] not in d and math.isfinite(stats["content_bits_per_byte"])
        d[meta["mode"]] = stats["content_bits_per_byte"]
    for row in numbers.values():
        for window in ("long", "short"):
            half = row[window + "_half"]
            full = row[window + "_full"]
            row[window + "_gain_over_better_endpoint"] = min(row["raw"], full) - half
    if study == "E010":
        assert (
            abs(numbers["cooldown"]["tail_rate_sum"] - numbers["step"]["tail_rate_sum"])
            < 1e-12
        )
        old = json.loads(Path("results/E005-summary.json").read_text())["scores"]
        for arm in ("cooldown", "constant"):
            for name, key in (("raw", "raw"), ("long_full", "average")):
                numbers[arm][name + "_minus_previous"] = (
                    numbers[arm][name] - old[arm + "_" + key]
                )
    return numbers


if __name__ == "__main__":
    study = sys.argv[1]
    assert study in ("E010", "E011")
    print(
        json.dumps(
            audit(
                study,
                ["cooldown", "step", "constant"] if study == "E010" else ["cooldown"],
            ),
            indent=2,
        )
    )

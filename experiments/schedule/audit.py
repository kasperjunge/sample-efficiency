"""Verify every update and score and emit a compact paired comparison."""

import json
import math
from pathlib import Path


def updates(name, start, end):
    seen = []
    study = "E008" if name == "mean" else "E005"
    for line in Path(f"results/{study}-{name}.log").read_text().splitlines():
        if not line.startswith("step="):
            continue
        fields = {k: float(v) for k, v in (part.split("=") for part in line.split())}
        i = int(fields["step"])
        assert i == start + len(seen)
        assert fields["targets"] == i * 8192 and math.isfinite(fields["loss"])
        expected = 0.0003 * min(1, i / (15481 * 0.02))
        if name == "mean":
            expected = 0.0001647923076923077
        if name == "cooldown":
            expected = 0.00003 + 0.00027 * (3251 - i) / 650
        assert math.isclose(fields["lr"], expected, abs_tol=1e-12)
        seen.append(fields)
    assert seen[-1]["step"] == end
    return seen


def main():
    prefix = updates("prefix", 1, 2601)
    control = updates("constant", 2602, 3251)
    treatment = updates("cooldown", 2602, 3251)
    scores = {}
    for line in Path("results/E005-fork.log").read_text().splitlines():
        if line.startswith("score "):
            _, arm, mode = line.split()
            key = arm + "_" + mode
        elif line.startswith("{"):
            row = json.loads(line)
            assert (
                row["step"] == 3251
                and row["targets"] == 268800
                and row["split"] == "validation"
            )
            assert key not in scores
            scores[key] = row["content_bits_per_byte"]
    x = scores["constant_raw"]
    y = scores["cooldown_raw"]
    assert len(scores) == 4
    meta = json.loads(Path("results/reference.json").read_text())
    assert (
        meta["last_full_update"] == 3251 and meta["targets"] == control[-1]["targets"]
    )
    print(
        json.dumps(
            {
                "scores": scores,
                "cooldown_gain": x - y,
                "fraction_of_gap_closed": (x - y) / (x - 1.25),
                "constant_average_gain": x - scores["constant_average"],
                "cooldown_average_gain": y - scores["cooldown_average"],
                "targets_per_arm": int(control[-1]["targets"]),
                "bytes_per_arm": meta["bytes_at_update"],
                "physical_updates": len(prefix) + len(control) + len(treatment),
                "initial_losses": [control[0]["loss"], treatment[0]["loss"]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

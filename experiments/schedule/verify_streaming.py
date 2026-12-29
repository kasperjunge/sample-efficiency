"""Recompute the session summaries without training, MLX or local model files."""

import json
import math
import subprocess
import sys
from pathlib import Path


def check_summary(script, output, *args):
    cmd = [sys.executable, str(Path(__file__).with_name(script)), *args]
    measured = json.loads(subprocess.check_output(cmd))
    assert measured == json.loads(Path("results", output).read_text()), output


def check_rows():
    x = json.loads(Path("results/E013-summary.json").read_text())
    sizes = x["bytes_by_row"]
    assert len(sizes) == 525 and sum(sizes) == 1085549
    for name, rows in x["bits_by_row"].items():
        assert abs(math.fsum(rows) / sum(sizes) - x["scores"][name]) < 1e-12
        if name == "short_full":
            continue
        diffs = [
            a - b for a, b in zip(x["bits_by_row"]["short_full"], rows, strict=True)
        ]
        g = x["gains_over_short"][name]
        assert sum(v > 0 for v in diffs) == g["rows_won"]
        assert abs(math.fsum(diffs) / sum(sizes) - g["bpb_gain"]) < 1e-12
        omissions = [
            math.fsum(diffs[:i] + diffs[i + 25 :]) / sum(sizes[:i] + sizes[i + 25 :])
            for i in range(0, 525, 25)
        ]
        for a, b in zip(
            g["omit_group_range"], [min(omissions), max(omissions)], strict=True
        ):
            assert abs(a - b) < 1e-12


def check_distance():
    meta, score = [
        json.loads(s) for s in Path("results/E016.jsonl").read_text().splitlines()
    ]
    assert abs(meta["alpha"] * meta["long"] - meta["short"]) < 1e-12
    assert score["split"] == "validation" and score["targets"] == 268800
    assert score["step"] == 3251 and math.isfinite(score["content_bits_per_byte"])


if __name__ == "__main__":
    for study in ("E010", "E011"):
        check_summary("blend_audit.py", study + "-summary.json", study)
    check_summary("age.py", "E012-summary.json")
    check_summary("annealing.py", "E014-summary.json")
    check_summary("proposed_pair.py", "proposed-pair.json")
    check_rows()
    check_distance()
    print("Verified summaries, row omissions and distance metadata.")

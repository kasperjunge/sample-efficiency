"""Audit seed 44 pairing and compare within-seed differences with E015."""

import json
import math
import re
from pathlib import Path

arms = ("cooldown", "two_drop")
traces = {"prefix": []}
hashes = {}
part = "prefix"
for line in Path("results/E017.log").read_text().splitlines():
    if line.startswith("branch "):
        _, part, digest = line.split()
        assert part == arms[len(hashes)] and re.fullmatch("[0-9a-f]{64}", digest)
        hashes[part] = digest
        traces[part] = []
    elif line and line[0].isdigit():
        step, rate, loss, speed = map(float, line.split())
        assert math.isfinite(loss) and speed > 0
        assert step == len(traces[part]) + (1 if part == "prefix" else 2602)
        traces[part].append((rate, loss))

assert len(traces["prefix"]) == 2601
for i, (rate, _) in enumerate(traces["prefix"], 1):
    assert abs(rate - 0.0003 * min(1, i / (15481 * 0.02))) < 1e-14
assert hashes["cooldown"] == hashes["two_drop"]
assert traces["cooldown"][0][1] == traces["two_drop"][0][1]
sums = {}
for arm, prior in zip(arms, ("E010-cooldown", "E015-two_drop"), strict=True):
    rates = [r for r, _ in traces[arm]]
    old = [
        float(s.split()[1])
        for s in Path(f"results/{prior}.log").read_text().splitlines()
        if s and s[0].isdigit()
    ]
    assert rates == old and len(rates) == 650 and rates[-1] == 0.00003
    sums[arm] = math.fsum(rates)
    assert abs(sums[arm] - 0.107115) < 1e-12
data = [json.loads(s) for s in Path("results/E017.jsonl").read_text().splitlines()]
scores = {}
for arm, meta, row in zip(arms, data[::2], data[1::2], strict=True):
    assert meta == {"arm": arm, "mode": "raw"}
    assert (
        row["step"] == 3251
        and row["split"] == "validation"
        and row["targets"] == 268800
    )
    scores[arm] = {k: row[k] for k in ("nll", "content_bits_per_byte")}
    assert all(math.isfinite(x) for x in scores[arm].values())
diff = {k: scores["two_drop"][k] - v for k, v in scores["cooldown"].items()}
prev = json.loads(Path("results/E015-summary.json").read_text())["two_minus_linear"]
print(
    json.dumps(
        {
            "seed": 44,
            "prefix_sha256": hashes["cooldown"],
            "first_tail_loss": traces["cooldown"][0][1],
            "rate_sums": sums,
            "scores": scores,
            "two_minus_linear": diff,
            "seed42_two_minus_linear": prev,
            "paired_mean": {k: (v + prev[k]) / 2 for k, v in diff.items()},
        },
        indent=2,
    )
)

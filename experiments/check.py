"""Cross-check raw observations and accounting from the project root."""

import json
from math import isclose
from pathlib import Path


def records(name):
    return [
        json.loads(line)
        for line in Path(f"results/{name}.jsonl").read_text().splitlines()
    ]


pilot = records("E001")
for seed in [11, 22, 33, 44]:
    group = [r for r in pilot if r["seed"] == seed]
    assert len(group) == 12
    first = [r["loss"] for r in group if r.get("step") == 1]
    assert first[0] == first[1]
    assert all(r["params"] == 1509888 for r in group if "params" in r)

for name, n in (("E002", 6), ("E004", 4)):
    rows = records(name)
    assert len({r["checkpoint"] for r in rows}) == n
    for r in rows:
        share = r["rare_share"]
        assert isclose(
            r["validation"],
            r["rare"] * share + r["common"] * (1 - share),
            abs_tol=1e-10,
        )
    if name == "E002":
        for r in rows:
            if r["arm"] != "base":
                base = next(
                    q for q in rows if q["seed"] == r["seed"] and q["arm"] == "base"
                )
                assert r["validation"] < base["validation"]

diagnostic = json.loads(Path("results/E003.json").read_text())
assert len(diagnostic["pairs"]) == 6
assert all(r["first_spread"] > r["independent_spread"] for r in diagnostic["pairs"])
print("Checkpoint, endpoint and partition checks passed.")

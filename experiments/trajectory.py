"""Verify E004 pairs and summarize changes in generalization."""

import json
from pathlib import Path
from statistics import mean

records = {}
for line in Path("results/E004.jsonl").read_text().splitlines():
    r = json.loads(line)
    k = (r["seed"], r["epoch"], r["arm"])
    assert k not in records
    records[k] = r
assert len(records) == 28
out = []
for seed in range(201, 205):
    base = records[seed, 1, "base"]
    for epoch in (2, 3, 4):
        a, b = [records[seed, epoch, arm] for arm in ("replay", "fresh")]
        assert base["checkpoint"] == a["checkpoint"] == b["checkpoint"]
        assert base["train_bytes"] * epoch == a["train_bytes"] == b["train_bytes"]

        def diff(key, a=a, b=b):
            return a[key] - b[key]

        out.append(
            {
                "seed": seed,
                "epoch": epoch,
                "base": base["validation"],
                "fresh": b["validation"],
                "replay": a["validation"],
                "gap": diff("validation"),
                "familiar_gap": diff("familiar"),
                "first_spread": diff("rare") - diff("common"),
                "independent_spread": diff("independent_rare")
                - diff("independent_common"),
            }
        )
changes = [out[i + 2]["gap"] - out[i]["gap"] for i in range(0, len(out), 3)]
means = {
    epoch: {
        key: mean(r[key] for r in out if r["epoch"] == epoch)
        for key in out[0]
        if key not in ("seed", "epoch")
    }
    for epoch in (2, 3, 4)
}
print(
    json.dumps(
        {
            "pairs": out,
            "changes": changes,
            "mean_change": mean(changes),
            "means": means,
        },
        indent=2,
    )
)

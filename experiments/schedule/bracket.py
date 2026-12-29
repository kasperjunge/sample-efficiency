"""Find the adjacent logged reference scores for each endpoint."""

import csv
import json
from pathlib import Path

scores = json.loads(Path("results/E008-summary.json").read_text())["scores"]
history = list(csv.DictReader(Path("baseline.csv").read_text().splitlines()))
out = {}
for arm, bpb in scores.items():
    if arm.endswith("_raw"):
        i = next(
            i for i, row in enumerate(history) if float(row["validation_bpb"]) <= bpb
        )
        out[arm] = {
            "bpb": bpb,
            "previous": history[i - 1] if i else None,
            "first_recorded_match": history[i],
        }
print(json.dumps(out, indent=2))

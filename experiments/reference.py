"""Audit the recorded scores without loading any training checkpoints."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
assert json.loads((root / "manifest.json").read_text()) == json.loads(
    Path("baseline-manifest.json").read_text()
)
rebuilt = subprocess.check_output([sys.executable, "baseline.py", root], text=True)
assert rebuilt == Path("baseline.csv").read_text()
rows = list(csv.DictReader(rebuilt.splitlines()))
hit = next(i for i, row in enumerate(rows) if float(row["validation_bpb"]) <= 1.25)
limit = int(rows[hit]["scored_content_bytes"]) // 2
data = np.memmap(root / "train.rows", dtype="<u2", mode="r").reshape(-1, 513)
vocab = json.loads((root / "tokenizer.json").read_text())["model"]["vocab"]
width = np.zeros(8192, dtype=np.int16)
for token, index in vocab.items():
    width[index] = len(token)
curve = width[data[: 16 * 6500, 1:]].reshape(6500, -1).sum(axis=1).cumsum()
assert curve[-1] == int(rows[hit]["scored_content_bytes"])
updates = int(np.searchsorted(curve, limit, side="right"))
print(
    json.dumps(
        {
            "previous": rows[hit - 1],
            "first_recorded": rows[hit],
            "limit": limit,
            "last_full_update": updates,
            "bytes_at_update": int(curve[updates - 1]),
            "next_update_bytes": int(curve[updates]),
            "targets": updates * 8192,
            "scores_verified": len(rows),
        },
        indent=2,
    )
)

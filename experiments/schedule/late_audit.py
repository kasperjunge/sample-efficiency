"""Audit E018 against local training rows and the original scorer outputs."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

root = Path(".runs/E005")
sample = json.loads(Path("results/E018-sample.json").read_text())
manifest = json.loads((root / "manifest.json").read_text())


def verify(filename, expected):
    with (root / filename).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected


for split in ("train", "validation"):
    verify(split + ".rows", manifest[split]["sha256"])
verify("tokenizer.json", manifest["tokenizer_sha256"])
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
width = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0] * 3)
train = np.memmap(root / "train.rows", dtype="<u2", mode="r").reshape(-1, 513)
validation = np.fromfile(root / "validation.rows", dtype="<u2").reshape(525, 513)
n = 2601 * 16
prefix = set(map(bytes, train[:n]))
valid = set(map(bytes, validation))
assert len(prefix) == n and not valid & prefix
prior = int(width[train[:n, 1:]].sum())
assert prior == sample["prefix_bytes"] == 84773189
expected = Path("results/E005-fork.log").read_text().splitlines()[0].split()[1]
verify("prefix.safetensors", expected)
data = [json.loads(s) for s in Path("results/E018.jsonl").read_text().splitlines()]
scores = {}
unique = {}
for arm, meta, row in zip(
    ("prefix", "fresh", "replay"), data[::2], data[1::2], strict=True
):
    assert meta == {"arm": arm, "prefix": expected}
    assert row["step"] == (2601 if arm == "prefix" else 3251)
    assert row["split"] == "validation" and row["targets"] == 268800
    scores[arm] = row["content_bits_per_byte"]
    assert math.isfinite(scores[arm])
    if arm == "prefix":
        continue
    idx = np.array(sample[arm]["indices"])
    assert len(set(idx)) == len(idx) == 10400
    assert (idx >= 0).all() and (idx < len(train)).all()
    assert ((idx < n) == (arm == "replay")).all()
    rows = train[idx]
    texts = set(map(bytes, rows))
    assert len(texts) == 10400 and not valid & texts
    assert len(texts & prefix) == (10400 if arm == "replay" else 0)
    tail = int(width[rows[:, 1:]].sum())
    assert tail == sample["tail_bytes"] and prior + tail == 105960372
    unique[arm] = prior + (tail if arm == "fresh" else 0)
    log = Path(f"results/E018-{arm}.log").read_text().splitlines()
    assert "Resuming at 2601 completed updates" in log
    digest = hashlib.sha256(rows.tobytes()).hexdigest()
    assert digest == sample[arm]["sha256"] and "tail " + digest in log
    updates = [s.split() for s in log if s and s[0].isdigit()]
    assert len(updates) == 650
    for j, (step, rate, loss, speed) in enumerate(updates, 1):
        assert int(step) == 2601 + j and math.isfinite(float(loss)) and float(speed) > 0
        assert abs(float(rate) - (0.00003 + 0.00027 * (650 - j) / 650)) < 1e-14
gains = {a: scores["prefix"] - scores[a] for a in ("fresh", "replay")}
print(
    json.dumps(
        {
            "bpb": scores,
            "gains": gains,
            "replay_minus_fresh": scores["replay"] - scores["fresh"],
            "fraction_retained": gains["replay"] / gains["fresh"]
            if gains["fresh"] > 0
            else None,
            "distinct_row_bytes": unique,
            "training_bytes_per_arm": prior + tail,
            "tail_targets_per_arm": len(rows) * 512,
            "preparation_seconds": sample["preparation_seconds"],
        },
        indent=2,
    )
)

"""Cross-fit temperature scaling on alternating validation rows. Never read test data."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

GRID = np.array([0.85, 0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1, 1.15])


def measure(model, arm, rows, deadline):
    weights, tok, step, manifest = model.load(arm + ".safetensors")
    assert step == 3251 and len(rows) == manifest["validation"]["rows"]
    width = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0, 0, 0])
    y = rows[:, 1:]
    size = width[y].sum()
    content = y < 8189
    losses = []
    predictions = []
    for i in range(0, len(rows), 4):
        if time.time() > deadline:
            raise TimeoutError("Diagnostic budget exhausted")
        seq = mx.array(rows[i : i + 4].astype(np.int32))
        logits = model.forward(weights, seq[:, :-1])
        true = mx.take_along_axis(logits, seq[:, 1:, None], axis=-1).squeeze(-1)
        predictions.append(np.array(mx.argmax(logits, axis=-1)))
        group = []
        for t in GRID:
            nll = np.array(mx.logsumexp(logits / float(t), axis=-1) - true / float(t))
            group.append((nll * content[i : i + 4]).sum(axis=1, dtype=np.float64))
        losses.append(np.stack(group, axis=1))
    bits = np.concatenate(losses) / math.log(2)
    assert np.isfinite(bits).all()
    best = []
    total = 0.0
    even = np.arange(len(rows)) % 2 == 0
    for fold in (even, ~even):
        j = bits[fold].sum(axis=0).argmin()
        best.append(float(GRID[j]))
        total += bits[~fold, j].sum()
    pred = np.concatenate(predictions)
    raw = bits[:, GRID.tolist().index(1.0)]
    return (
        {
            "raw": float(raw.sum() / size),
            "temperatures": best,
            "crossfit": float(total / size),
            "top1": float((pred[content] == y[content]).mean()),
            "grid_bpb": (bits.sum(axis=0) / size).tolist(),
        },
        raw,
        pred[content],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trainer", type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.trainer.resolve()))
    import model

    results = Path("results").resolve()
    os.chdir(".runs/E005")
    blob = Path("validation.rows").read_bytes()
    assert (
        hashlib.sha256(blob).hexdigest()
        == json.loads(Path("manifest.json").read_text())["validation"]["sha256"]
    )
    rows = np.frombuffer(blob, dtype="<u2").reshape(-1, 513)
    a, abits, ap = measure(model, "constant", rows, args.deadline)
    b, bbits, bp = measure(model, "cooldown", rows, args.deadline)
    scores = json.loads((results / "E005-summary.json").read_text())["scores"]
    assert abs(a["raw"] - scores["constant_raw"]) < 1e-6
    assert abs(b["raw"] - scores["cooldown_raw"]) < 1e-6
    print(
        json.dumps(
            {
                "constant": a,
                "cooldown": b,
                "grid": GRID.tolist(),
                "prediction_disagreement": float((ap != bp).mean()),
                "rows_improved": int((bbits < abits).sum()),
                "rows": len(rows),
                "raw_gain": a["raw"] - b["raw"],
                "crossfit_gain": a["crossfit"] - b["crossfit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Prespecified seed 43 contrasts on saved FP32 vectors, with row sensitivity."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from fork import header, sha
from tokenizers import Tokenizer


def profile(spacing, alpha):
    ages = np.arange(6) * spacing
    mass = np.full(6, alpha / 6)
    mass[0] += 1 - alpha
    mean = float(mass @ ages)
    # From the last update backwards, the first rate is exactly 3e-5.
    sums = np.r_[0, np.cumsum(3e-5 + 2.7e-4 * np.arange(650) / 650)]
    return {
        "alpha": alpha,
        "mean_updates": mean,
        "sd_updates": math.sqrt(float(mass @ ((ages - mean) ** 2))),
        "exposure": float(mass @ sums[ages]),
        "final_weight": float(mass[0]),
    }


def by_row(vector):
    offset = 0
    weights = []
    for i in range(50):
        dims = table[str(i)]["shape"]
        size = math.prod(dims)
        w = vector[offset : offset + size].reshape(dims)
        weights.append(mx.array(w).astype(mx.bfloat16))
        offset += size
    assert offset == len(vector)
    bits = []
    for i in range(0, len(rows), 4):
        if time.time() >= args.deadline:
            raise TimeoutError
        group = mx.array(rows[i : i + 4].astype(np.int32))
        logits = model.forward(weights, group[:, :-1])
        true = mx.take_along_axis(logits, group[:, 1:, None], axis=-1).squeeze(-1)
        nll = np.array(mx.logsumexp(logits, axis=-1) - true)
        assert np.isfinite(nll).all()
        bits.extend(
            (nll * content[i : i + 4]).sum(axis=1, dtype=np.float64) / math.log(2)
        )
    return np.array(bits)


def compare(base, candidate):
    gain = base - candidate
    drop = (gain.sum() - gain.reshape(21, 25).sum(1)) / (
        sizes.sum() - sizes.reshape(21, 25).sum(1)
    )
    return {
        "bpb_gain": float(gain.sum() / sizes.sum()),
        "rows_won": int((gain > 0).sum()),
        "fraction_won": float((gain > 0).mean()),
        "omit_group_range": [float(drop.min()), float(drop.max())],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trainer", type=Path)
    p.add_argument("--deadline", type=int, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.trainer.resolve()))
    import model

    root = Path(".runs/E011")
    assert (
        sha(args.trainer / "model.py")
        == json.loads(Path("results/E005-build.json").read_text())["model.py"]
    )
    manifest = json.loads((root / "manifest.json").read_text())
    assert sha(root / "validation.rows") == manifest["validation"]["sha256"]
    assert sha(root / "tokenizer.json") == manifest["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    table = header(Path(".runs/E005/prefix.safetensors"))
    rows = np.fromfile(root / "validation.rows", dtype="<u2").reshape(525, 513)
    y = rows[:, 1:]
    content = y < 8189
    lengths = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0, 0, 0])
    sizes = lengths[y].sum(axis=1)
    target = profile(50, 1.0)
    alpha = target["exposure"] / profile(100, 1.0)["exposure"]
    profiles = {
        "short_full": target,
        "long_half": profile(100, 0.5),
        "matched": profile(100, alpha),
    }
    assert abs(profiles["matched"]["exposure"] - target["exposure"]) < 1e-14
    assert abs(profiles["long_half"]["mean_updates"] - target["mean_updates"]) < 1e-12
    raw, long, short = [
        np.load(root / (key + ".npy"), mmap_mode="r")
        for key in ("raw", "long", "short")
    ]
    previous = json.loads(Path("results/E011-summary.json").read_text())["cooldown"]
    bits = {"short_full": by_row(short), "long_half": by_row((raw + long) * 0.5)}
    for name, values in bits.items():
        assert abs(values.sum() / sizes.sum() - previous[name]) < 1e-5
    bits["matched"] = by_row(raw * (1 - alpha) + long * alpha)
    output = {
        "profiles": profiles,
        "validation_bytes": int(sizes.sum()),
        "scores": {
            name: float(vals.sum() / sizes.sum()) for name, vals in bits.items()
        },
        "gains_over_short": {
            name: compare(bits["short_full"], bits[name])
            for name in ("long_half", "matched")
        },
        "bytes_by_row": sizes.tolist(),
        "bits_by_row": {key: vals.tolist() for key, vals in bits.items()},
    }
    print(json.dumps(output, indent=2))

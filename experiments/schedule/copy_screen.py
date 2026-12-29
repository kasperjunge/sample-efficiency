"""E019. Build causal position distributions before looking up the next target."""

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

root = Path(".runs/E005")
results = Path("results")
decay = np.exp2(-np.arange(512) / 64)
mass = np.cumsum(decay)


def matches(history):
    for k in range(min(4, len(history) - 1), 0, -1):
        ending = history[-k:]
        pos = [j for j in range(k, len(history)) if history[j - k : j] == ending]
        if pos:
            return k, pos
    return 0, []


def cache(rows, deadline):
    rng = np.random.default_rng(1901)
    out = np.zeros((len(rows), 512, 6))
    for i, row in enumerate(rows.tolist()):
        assert time.time() < deadline
        h = []
        for t, x in enumerate(row[:-1]):
            if x >= 8189:
                h.clear()
                continue
            h.append(x)
            n = len(h)
            k, pos = matches(h)
            visible = np.array(h)
            shuffled = rng.permutation(visible)
            y = row[t + 1]
            out[i, t, :2] = n, k
            for j, values in enumerate((visible, shuffled)):
                out[i, t, 2 + j] = (
                    decay[n - 1 - np.flatnonzero(values == y)].sum() / mass[n - 1]
                )
                if pos:
                    out[i, t, 4 + j] = np.count_nonzero(values[pos] == y) / len(pos)
    return out


def weights(seed):
    if seed == 42:
        path = root / "cooldown.safetensors"
        assert (
            "endpoint cooldown " + sha(path)
            in (results / "E005-fork.log").read_text().splitlines()
        )
        params, meta = mx.load(str(path), return_metadata=True)
        assert int(meta["step"]) == 3251
        return [params[str(i)].astype(mx.bfloat16) for i in range(50)]
    path = Path(".runs/E011/raw.npy")
    assert (
        sha(path) + "  " + str(path)
        in (results / "E011-weights.sha256").read_text().splitlines()
    )
    v = np.load(path, mmap_mode="r")
    table = header(root / "prefix.safetensors")
    w = []
    i = 0
    for j in range(50):
        shape = table[str(j)]["shape"]
        n = math.prod(shape)
        w.append(mx.array(v[i : i + n].reshape(shape)).astype(mx.bfloat16))
        i += n
    assert i == v.size
    return w


def loss(model, rows, seed, deadline):
    w = weights(seed)
    assert sum(a.size for a in w) == 26747392
    blocks = []
    for i in range(0, len(rows), 4):
        assert time.time() < deadline
        x = mx.array(rows[i : i + 4].astype(np.int32))
        logits = model.forward(w, x[:, :-1])
        true = mx.take_along_axis(logits, x[:, 1:, None], axis=-1).squeeze(-1)
        blocks.append(np.array(mx.logsumexp(logits, axis=-1) - true))
    return np.concatenate(blocks).astype(float)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trainer", type=Path)
    p.add_argument("deadline", type=int)
    args = p.parse_args()
    assert (
        sha(args.trainer / "model.py")
        == json.loads((results / "E005-build.json").read_text())["model.py"]
    )
    sys.path.insert(0, str(args.trainer.resolve()))
    import model

    manifest = json.loads((root / "manifest.json").read_text())
    assert sha(root / "validation.rows") == manifest["validation"]["sha256"]
    assert sha(root / "tokenizer.json") == manifest["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    width = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0] * 3)
    rows = np.fromfile(root / "validation.rows", dtype="<u2").reshape(525, 513)
    sizes = width[rows[:, 1:]]
    assert sizes.sum() == 1085549
    scores = cache(rows, args.deadline)
    print("Causal cache ready", flush=True)
    data = {"cache": scores, "sizes": sizes}
    for seed, ref in [(42, 1.3127059722872747), (43, 1.330483010471631)]:
        nll = loss(model, rows, seed, args.deadline)
        bpb = nll[sizes > 0].sum() / math.log(2) / sizes.sum()
        assert np.isfinite(nll).all() and abs(bpb - ref) < 1e-5
        data[str(seed)] = nll
        print(seed, bpb, flush=True)
    with (results / "E019.npz").open("xb") as f:
        np.savez_compressed(f, **data)

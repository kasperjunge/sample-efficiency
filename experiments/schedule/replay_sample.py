"""Rejection sample complete ordered tails conditional on total target bytes."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from fork import sha
from tokenizers import Tokenizer

start = time.monotonic()
root = Path(".runs/E005")
manifest = json.loads((root / "manifest.json").read_text())
for name in ("train", "validation"):
    assert sha(root / (name + ".rows")) == manifest[name]["sha256"]
assert sha(root / "tokenizer.json") == manifest["tokenizer_sha256"]
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
width = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0] * 3)


def rows(name):
    return np.memmap(root / (name + ".rows"), dtype="<u2", mode="r").reshape(-1, 513)


train = rows("train")
sizes = np.concatenate([width[a[:, 1:]].sum(axis=1) for a in np.array_split(train, 64)])
n = 2601 * 16
k = 650 * 16
budget = 105960372
target = int(budget - sizes[:n].sum())
assert target == 21187183 and sizes[: n + k].sum() == budget


def keys(a):
    return [hashlib.sha256(row.tobytes()).digest() for row in a]


ids = keys(train)
valid = set(keys(rows("validation")))
prefix = set(ids[:n])
assert len(prefix) == n and not valid & prefix
seen = prefix | valid
fresh = []
for i in range(n, len(train)):
    if ids[i] not in seen:
        fresh.append(i)
        seen.add(ids[i])
report = {
    "prefix_bytes": budget - target,
    "tail_bytes": target,
    "targets": k * 512,
    "numpy": np.__version__,
}
for name, pool, seed in [
    ("replay", np.arange(n), 1801),
    ("fresh", np.array(fresh), 1802),
]:
    rng = np.random.default_rng(seed)
    sizes_pool = sizes[pool]
    for attempt in range(1, 500001):
        pick = rng.choice(len(pool), size=k, replace=False)
        if sizes_pool[pick].sum() == target:
            break
        if attempt % 1000 == 0 and time.monotonic() - start > 210:
            raise TimeoutError
    else:
        raise RuntimeError("No matching tail")
    selection = pool[pick]
    hashes = {ids[i] for i in selection}
    assert len(hashes) == k and not hashes & valid
    assert len(hashes & prefix) == (k if name == "replay" else 0)
    assert sizes[selection].sum() == target
    report[name] = {
        "seed": seed,
        "attempts": attempt,
        "pool": len(pool),
        "indices": selection.tolist(),
        "sha256": hashlib.sha256(train[selection].tobytes()).hexdigest(),
    }
    print(name, attempt, len(pool), time.monotonic() - start, flush=True)
report["preparation_seconds"] = time.monotonic() - start
with Path("results/E018-sample.json").open("x") as f:
    json.dump(report, f)

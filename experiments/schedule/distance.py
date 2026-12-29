"""Match distance in master weights before casting to BF16 for scoring."""

import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from fork import header, sha
from tokenizers import Tokenizer

root = Path(".runs/E011")
trainer = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(trainer))
import model

assert (
    sha(trainer / "model.py")
    == json.loads(Path("results/E005-build.json").read_text())["model.py"]
)
raw, long, short = [
    np.load(root / (key + ".npy"), mmap_mode="r") for key in ("raw", "long", "short")
]
aa = bb = ab = 0.0
for start in range(0, raw.size, 262144):
    sl = slice(start, start + 262144)
    a = long[sl].astype(float) - raw[sl]
    b = short[sl].astype(float) - raw[sl]
    aa += float(np.sum(a * a))
    bb += float(np.sum(b * b))
    ab += float(np.sum(a * b))
alpha = math.sqrt(bb / aa)
e = json.loads(Path("results/E013-summary.json").read_text())
print(
    json.dumps(
        {
            "long": math.sqrt(aa),
            "short": math.sqrt(bb),
            "half": math.sqrt(aa) / 2,
            "exposure_matched": math.sqrt(aa) * e["profiles"]["matched"]["alpha"],
            "cosine": ab / math.sqrt(aa * bb),
            "alpha": alpha,
        }
    ),
    flush=True,
)
if 0 < alpha <= 1:
    vec = raw * (1 - alpha) + long * alpha
    check = float(np.sqrt(np.sum((vec - raw) ** 2, dtype=np.float64)))
    assert abs(check / math.sqrt(bb) - 1) < 1e-5
    table = header(Path(".runs/E005/prefix.safetensors"))
    weights = []
    pos = 0
    for i in range(50):
        shape = table[str(i)]["shape"]
        n = math.prod(shape)
        weights.append(mx.array(vec[pos : pos + n].reshape(shape)).astype(mx.bfloat16))
        pos += n
    assert pos == vec.size
    import os

    os.chdir(root)
    manifest = json.loads(Path("manifest.json").read_text())
    assert sha(Path("tokenizer.json")) == manifest["tokenizer_sha256"]
    assert time.time() < int(sys.argv[2])
    model.evaluate(
        weights, Tokenizer.from_file("tokenizer.json"), 3251, manifest, "validation"
    )

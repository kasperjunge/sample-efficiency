"""One fresh paired training run with the prefix and endpoints held in RAM."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from fork import header, sha
from tokenizers import Tokenizer

trainer = Path(sys.argv[1]).resolve()
deadline = int(sys.argv[2])
sys.path.insert(0, str(trainer))
import model

results = Path("results").resolve()
builds = json.loads((results / "E005-build.json").read_text())
for name in ("model.py", "backend.cpp", "lib/libmlx.dylib"):
    assert sha(trainer / name) == builds[name]
source = (trainer / "backend.cpp").read_text()
assert source.count("random::seed(42);") == 1
work = Path(".runs/E017")
work.mkdir()
(work / "backend.cpp").write_text(
    source.replace("random::seed(42);", "random::seed(44);")
)
for name in ("manifest.json", "tokenizer.json", "train.rows", "validation.rows"):
    (work / name).symlink_to("../E005/" + name)
subprocess.run(
    [
        "xcrun",
        "clang++",
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-I" + str(work),
        "-isystem",
        str(trainer / ".mlx/mlx/include"),
        "experiments/schedule/replicate.cpp",
        "-L" + str(trainer / "lib"),
        "-lmlx",
        "-Wl,-rpath," + str(trainer / "lib"),
        "-o",
        str(work / "stream"),
    ],
    check=True,
)
os.chdir(work)
manifest = json.loads(Path("manifest.json").read_text())
assert sha(Path("train.rows")) == manifest["train"]["sha256"]
assert sha(Path("tokenizer.json")) == manifest["tokenizer_sha256"]
tok = Tokenizer.from_file("tokenizer.json")
table = header(Path("../E005/prefix.safetensors"))
vectors = []
with (results / "E017.log").open("xb") as log:
    proc = subprocess.Popen(
        ["./stream", str(deadline)], stdout=subprocess.PIPE, stderr=log
    )
    try:
        for _ in range(2):
            data = proc.stdout.read(26747392 * 4)
            assert len(data) == 26747392 * 4
            vectors.append(np.frombuffer(data, dtype="<f4"))
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
for arm, vec in zip(("cooldown", "two_drop"), vectors, strict=True):
    assert time.time() < deadline
    weights = []
    i = 0
    for n in range(50):
        dims = table[str(n)]["shape"]
        j = i + int(np.prod(dims))
        weights.append(mx.array(vec[i:j].reshape(dims)).astype(mx.bfloat16))
        i = j
    assert i == vec.size
    print(json.dumps({"arm": arm, "mode": "raw"}), flush=True)
    model.evaluate(weights, tok, 3251, manifest, "validation")
    sys.stdout.flush()

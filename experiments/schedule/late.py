"""Run two continuations from an identical, read-only seed 42 prefix."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from fork import header, sha

trainer = Path(sys.argv[1]).resolve()
deadline = int(sys.argv[2])
sys.path.insert(0, str(trainer))
import model

results = Path("results").resolve()
builds = json.loads((results / "E005-build.json").read_text())
for name in ("model.py", "backend.cpp", "lib/libmlx.dylib"):
    assert sha(trainer / name) == builds[name]
sample = json.loads((results / "E018-sample.json").read_text())
work = Path(".runs/E018")
work.mkdir()
for name in ("manifest.json", "tokenizer.json", "train.rows", "validation.rows"):
    (work / name).symlink_to("../E005/" + name)
(work / "state.safetensors").symlink_to("../E005/prefix.safetensors")
subprocess.run(
    [
        "xcrun",
        "clang++",
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-I" + str(trainer),
        "-isystem",
        str(trainer / ".mlx/mlx/include"),
        "experiments/schedule/late.cpp",
        "-L" + str(trainer / "lib"),
        "-lmlx",
        "-Wl,-rpath," + str(trainer / "lib"),
        "-o",
        str(work / "stream"),
    ],
    check=True,
)
os.chdir(work)
state = Path("state.safetensors")
expected = (results / "E005-fork.log").read_text().splitlines()[0].split()[1]
assert sha(state) == expected
weights, tok, step, manifest = model.load(str(state))
assert step == 2601 and sha(Path("train.rows")) == manifest["train"]["sha256"]
table = header(state)


def score(arm, weights, step):
    assert time.time() < deadline
    print(json.dumps({"arm": arm, "prefix": expected}), flush=True)
    model.evaluate(weights, tok, step, manifest, "validation")
    sys.stdout.flush()


score("prefix", weights, step)
for arm in ("fresh", "replay"):
    assert sha(state) == expected
    np.array(sample[arm]["indices"], dtype="<u4").tofile(arm + ".idx")
    log = results / f"E018-{arm}.log"
    with log.open("xb") as out:
        data = subprocess.check_output(
            ["./stream", arm, str(deadline)],
            stderr=out,
            timeout=max(1, deadline - time.time()),
        )
    assert "tail " + sample[arm]["sha256"] in log.read_text().splitlines()
    vec = np.frombuffer(data, dtype="<f4")
    assert vec.size == 26747392
    weights = []
    i = 0
    for n in range(50):
        dims = table[str(n)]["shape"]
        j = i + int(np.prod(dims))
        weights.append(mx.array(vec[i:j].reshape(dims)).astype(mx.bfloat16))
        i = j
    assert i == vec.size
    score(arm, weights, 3251)
assert sha(state) == expected

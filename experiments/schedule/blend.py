"""Run one arm at a time. Retain the seed 43 weight vectors for paired analyses."""

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import mlx.core as mx
import numpy as np
from fork import header, sha


def score(mode, params, step=3251):
    if time.time() > args.deadline:
        raise TimeoutError
    weights = [mx.array(a).astype(mx.bfloat16) for a in params]
    print(json.dumps({"arm": arm, "mode": mode, "at": time.time()}), flush=True)
    model.evaluate(weights, tok, step, manifest, "validation")
    sys.stdout.flush()


def run():
    long = None
    short = None
    with (results / f"{args.study}-{arm}.log").open("xb") as log:
        proc = subprocess.Popen(
            ["./stream", arm, str(args.deadline)], stdout=subprocess.PIPE, stderr=log
        )
        try:
            for j in range(11):
                raw = proc.stdout.read(26747392 * 4)
                if len(raw) != 26747392 * 4:
                    raise RuntimeError(f"short snapshot {j}")
                final = np.frombuffer(raw, dtype="<f4")
                if j % 2 == 0:
                    long = final.copy() if j == 0 else long + final
                if j >= 5:
                    short = final.copy() if j == 5 else short + final
            assert proc.wait(timeout=20) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def shape(vector):
        return [vector[i:j].reshape(dims) for i, j, dims in slices]

    if args.study == "E011":
        for name, vector in (("raw", final), ("long", long / 6), ("short", short / 6)):
            assert vector.dtype == np.float32 and vector.size == 26747392
            with Path(name + ".npy").open("xb") as target:
                np.save(target, vector, allow_pickle=False)
    score("raw", shape(final))
    for window, avg in [("long", long / 6), ("short", short / 6)]:
        score(window + "_half", shape((avg + final) * 0.5))
        score(window + "_full", shape(avg))
    # Secondary study only after all E011 scores have been emitted.
    if args.study == "E011":
        with (results / "E012.jsonl").open("x") as stream, redirect_stdout(stream):
            for alpha in (0.25, 0.75):
                score(f"long_{alpha}", shape(final * (1 - alpha) + (long / 6) * alpha))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trainer", type=Path)
    p.add_argument("--deadline", type=int, required=True)
    p.add_argument("--study", choices=("E010", "E011"), default="E010")
    p.add_argument("--arms", nargs="+", default=["cooldown", "step", "constant"])
    args = p.parse_args()
    trainer = args.trainer.resolve()
    sys.path.insert(0, str(trainer))
    import model

    results = Path("results").resolve()
    builds = json.loads((results / "E005-build.json").read_text())
    for name in ("model.py", "backend.cpp", "lib/libmlx.dylib"):
        assert sha(trainer / name) == builds[name]
    os.chdir(Path(".runs") / args.study)
    if args.study == "E011":
        assert args.arms == ["cooldown"] and not Path("state.safetensors").exists()
        # Read parameter shapes only from the old prefix. Fresh training runs in a
        # separate process with its own empty directory and initialization.
    state = Path("../E005/prefix.safetensors")
    assert (results / "E005-fork.log").read_text().splitlines()[0] == "prefix " + sha(
        state
    )
    from tokenizers import Tokenizer

    manifest = json.loads(Path("manifest.json").read_text())
    assert sha(Path("tokenizer.json")) == manifest["tokenizer_sha256"]
    assert sha(Path("train.rows")) == manifest["train"]["sha256"]
    tok = Tokenizer.from_file("tokenizer.json")
    table = header(state)
    slices = []
    i = 0
    for n in range(50):
        dims = table[str(n)]["shape"]
        j = i + int(np.prod(dims))
        slices.append((i, j, dims))
        i = j
    assert i == 26747392
    for arm in args.arms:
        run()

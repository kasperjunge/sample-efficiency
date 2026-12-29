"""Continue a finished 2601-step prefix twice, serially. Refuse existing outputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        assert 0 < n < 1_000_000
        return json.loads(f.read(n))


def step(path):
    return int(header(path)["__metadata__"]["step"])


def accumulate(path, avg, count):
    # Safetensors data is little-endian. Read only model parameters, not Adam moments.
    table = header(path)
    with path.open("rb") as stream:
        offset = 8 + int.from_bytes(stream.read(8), "little")
        for i in range(50):
            item = table[str(i)]
            assert item["dtype"] == "F32"
            start, end = item["data_offsets"]
            stream.seek(offset + start)
            data = np.fromfile(stream, dtype="<f4", count=(end - start) // 4).reshape(
                item["shape"]
            )
            if count == 1:
                avg.append(data)
            else:
                avg[i] += (data - avg[i]) / count
    assert sum(a.size for a in avg) == 26747392


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trainer", type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--mean", action="store_true")
    args = parser.parse_args()
    study = "E008" if args.mean else "E005"
    trainer = args.trainer.resolve()
    results = Path("results").resolve()
    builds = json.loads((results / f"{study}-build.json").read_text())
    root = Path(".runs/E005").resolve()
    os.chdir(root)
    sys.path.insert(0, str(trainer))
    import model

    assert sha(trainer / "model.py") == builds["model.py"]
    current = Path("state.safetensors")
    prefix = Path("prefix.safetensors")
    if not args.mean:
        assert step(current) == 2601
        prefix.hardlink_to(current)
    else:
        assert not current.exists()
        assert step(prefix) == 2601
        assert (results / "E005-fork.log").read_text().splitlines()[
            0
        ] == "prefix " + sha(prefix)
    original = sha(prefix)
    print("prefix", original, flush=True)
    arms = [
        ("constant", trainer / "train", "train"),
        ("cooldown", root / "cooldown-build/train", "cooldown/train"),
    ]
    if args.mean:
        arms = [("mean", root / "mean-build/train", "mean/train")]
    for arm, exe, key in arms:
        assert not Path(arm + ".safetensors").exists()
        assert sha(exe) == builds[key]
        if arm != "constant":
            current.hardlink_to(prefix)
        assert sha(current) == original
        avg = []
        with (results / f"{study}-{arm}.log").open("x") as log:
            for n, stop in enumerate(range(2751, 3252, 100), 1):
                assert shutil.disk_usage(".").free > 10 * 1024**3
                remaining = args.deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError("Research window exhausted")
                subprocess.run(
                    [exe, "rows", "train.rows", "15481", str(stop), "validation.rows"],
                    stdout=log,
                    check=True,
                    timeout=remaining,
                )
                assert step(current) == stop and not current.samefile(prefix)
                accumulate(current, avg, n)
                print(time.time(), arm, stop, flush=True)
        assert sha(prefix) == original
        dest = Path(arm + ".safetensors")
        current.rename(dest)
        print("endpoint", arm, sha(dest), flush=True)
        weights, tok, last, manifest = model.load(str(dest))
        for mode, params in [
            ("raw", weights),
            ("average", [mx.array(a).astype(mx.bfloat16) for a in avg]),
        ]:
            if time.time() > args.deadline:
                raise TimeoutError("Scoring budget exhausted")
            print("score", arm, mode, flush=True)
            model.evaluate(params, tok, last, manifest, "validation")


if __name__ == "__main__":
    main()

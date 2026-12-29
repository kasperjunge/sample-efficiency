"""Serial verification of imported-state continuations or native weighting controls."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sample_efficiency.data import dataset, read, sha
from sample_efficiency.train import ordering, rate

HERE = Path(__file__).parent


def launch(name, script, options, args, minimum):
    path = args.directory / f"{name}.json"
    remaining = int(args.deadline - time.monotonic())
    if remaining < minimum:
        print("Insufficient time for", name, remaining, flush=True)
        return None
    cmd = [
        sys.executable,
        str(HERE / script),
        "--device",
        args.device,
        "--seconds",
        str(remaining),
        "--output",
        str(path),
        *map(str, options),
    ]
    print("Starting", name, remaining, "seconds left", flush=True)
    with path.with_suffix(".log").open("x") as log:
        subprocess.run(
            cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=remaining
        )
    result = read(path)
    print("Scored", name, result.get("validation", result), flush=True)
    return result


def continuations(args):
    rows, widths = dataset("train")
    sample = read(Path("results/E018-sample.json"))
    scores = {}
    for name in ("linear", "constant", "mean", "step", "two-drop", "fresh", "replay"):
        tail = name if name in ("fresh", "replay") else "original"
        schedule = name if tail == "original" else "linear"
        ids = ordering(tail)
        data = rows[ids[41616:]]
        digest = hashlib.sha256(data).hexdigest()
        assert widths[data[:, 1:]].sum() == 21187183
        if tail != "original":
            assert digest == sample[tail]["sha256"]
            assert digest in Path(f"results/E018-{tail}.log").read_text()
        options = ["--arm", "A", "--prefix", "--schedule", schedule, "--tail", tail]
        if name in ("linear", "constant"):
            options.append("--averages")
        out = launch(name, "train.py", options, args, 1000)
        if out is None:
            break
        assert len(out["updates"]) == 650 and out["updates"][-1]["bytes"] == 105960372
        assert out["unique_row_bytes"] == (84773189 if tail == "replay" else 105960372)
        for step, record in enumerate(out["updates"], 2602):
            assert (
                record["step"] == step
                and abs(record["lr"] - rate(step, schedule)) < 1e-14
            )
        scores[name] = {
            "bpb": out["validation"]["raw"],
            "tail_sha256": digest,
            "averages": {
                k: v["raw"] for k, v in out.items() if k.startswith("average_")
            },
        }
    return scores


def controls(args):
    base = args.pairs / "A42.pt"
    scores = {}
    ordered = [
        ("fit42", 1450),
        ("C", 5100),
        ("D", 4200),
        ("K", 4200),
        ("R", 4200),
        ("U", 4200),
        ("fit43", 1450),
    ]
    stream = args.directory / "C.npy"
    for name, minimum in ordered:
        if name.startswith("fit"):
            seed = name[-2:]
            options = [
                "--base",
                args.pairs / f"A{seed}.pt",
                "--steps",
                "3251",
                "--seed",
                seed,
                "--save",
                args.directory / f"gates{seed}.npz",
            ]
            out = launch(name, "calibrate.py", options, args, minimum)
            if out is None:
                continue
            assert out["steps"] == 3251 and out["bytes"] == 105960372
            scores[name] = out
            continue
        if name != "U" and (
            "fit42" not in scores or (name != "C" and "C" not in scores)
        ):
            continue
        options = ["--arm", name]
        if name == "C":
            options.extend(
                ["--teacher", base, "--gates", args.directory / "gates42.npz"]
            )
        if name != "U":
            options.extend(["--weights", stream])
        out = launch(name, "train.py", options, args, minimum)
        if out is None:
            continue
        assert len(out["updates"]) == 3251 and out["updates"][-1]["bytes"] == 105960372
        scores[name] = out["validation"]
        if name == "C":
            weights = np.load(stream, mmap_mode="r")
            assert (
                weights.shape == (3251, 16, 512)
                and 0 <= weights.min() <= weights.max() <= 1
            )
            scores["stream_sha256"] = sha(stream)
        elif name != "U":
            assert sha(stream) == scores["stream_sha256"]
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["continuations", "controls"])
    p.add_argument("--device", required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--pairs", type=Path, default=Path("results/torch-native-pairs"))
    args = p.parse_args()
    args.deadline = time.monotonic() + args.seconds
    args.directory.mkdir(parents=True, exist_ok=False)
    scores = continuations(args) if args.phase == "continuations" else controls(args)
    with (args.directory / "summary.json").open("x") as out:
        json.dump(scores, out, indent=2, allow_nan=False)

"""Run full A and B pairs serially, enforcing one wall-clock allowance."""

import argparse
import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from sample_efficiency.provenance import provenance

CONFIG = Path(__file__).with_name("config.toml")
PROTOCOL = tomllib.loads(CONFIG.read_text())


def compare(seed, plain, joint, references=Path("results")):
    for result, arm in [(plain, "A"), (joint, "B")]:
        assert result["config"]["arm"] == arm and result["config"]["seed"] == seed
        assert (
            result["targets"] == 26632192
            and result["updates"][-1]["bytes"] == 105960372
        )
        assert (
            len(result["updates"]) == PROTOCOL["steps"]
            and result["config"]["schedule"] == PROTOCOL["schedule"]
        )
        assert result["config"]["tail"] == "original" and not result["config"]["prefix"]
    for k in ["device", "dtype", "mlx_init", "data"]:
        assert plain["config"][k] == joint["config"][k]
    ref_path = references / ("E020.json" if seed == 42 else "E021.json")
    scores = {
        "raw": plain["validation"]["raw"],
        "fixed": plain["validation"]["fixed"],
        "joint": joint["validation"]["joint"],
    }
    delta = close = None
    if ref_path.is_file():
        ref = json.loads(ref_path.read_text())["steps"]["3251"]
        delta = {k: v - ref[k] for k, v in scores.items()}
        close = all(abs(x) <= 0.003 for x in delta.values())
    gain = scores["fixed"] - scores["joint"]
    return {
        "seed": seed,
        "bpb": scores,
        "delta_from_mlx": delta,
        "joint_gain": gain,
        "direction_replicated": gain > PROTOCOL["minimum_gain_bpb"],
        "close_endpoints": close,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        choices=PROTOCOL["seeds"],
        default=PROTOCOL["seeds"],
    )
    p.add_argument("--data", type=Path, default=Path(".runs/E005"))
    p.add_argument("--mlx-init", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.seconds <= 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("supply a positive time allowance and distinct seeds")
    args.directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "experiment": "E029",
        "protocol": PROTOCOL,
        "options": vars(args),
        "provenance": provenance(),
    }
    (args.directory / "run.json").write_text(
        json.dumps(metadata, default=str, indent=2)
    )
    deadline = time.monotonic() + args.seconds
    for seed in args.seeds:
        pair = []
        for arm in "AB":
            path = args.directory / f"{arm}{seed}.json"
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError("pair budget exhausted")
            command = [
                sys.executable,
                "-m",
                "sample_efficiency.train",
                "--steps",
                str(PROTOCOL["steps"]),
                "--schedule",
                PROTOCOL["schedule"],
                "--dtype",
                PROTOCOL["dtype"],
                "--device",
                args.device,
                "--data",
                str(args.data),
                "--seed",
                str(seed),
                "--arm",
                arm,
                "--seconds",
                str(remaining),
                "--output",
                str(path),
            ]
            if args.mlx_init:
                command.append("--mlx-init")
            if args.save:
                command.extend(["--save", str(path.with_suffix(".pt"))])
            with path.with_suffix(".log").open("x") as out:
                subprocess.run(
                    command,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=remaining,
                )
            pair.append(json.loads(path.read_text()))
        comparison = compare(seed, *pair)
        with (args.directory / f"pair-{seed}.json").open("x") as out:
            json.dump(comparison, out, indent=2, allow_nan=False)
        print(comparison, flush=True)


if __name__ == "__main__":
    main()

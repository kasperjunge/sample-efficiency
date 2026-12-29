"""Summarize actual migration measurements, without loading model weights."""

import json
import re
import statistics
from pathlib import Path

R = Path("results")


def read(name):
    return json.loads((R / name).read_text())


def replay(rows):
    assert [r["seed"] for r in rows] == list(range(101, 107))
    comparisons = []
    for r in rows:

        def fresh(k, r=r):
            return (r["fresh"][k] + r["replica"][k]) / 2

        a, b, c = (
            r["base"]["validation"],
            r["replay"]["validation"],
            fresh("validation"),
        )
        comparisons.append(
            {
                "seed": r["seed"],
                "fresh_advantage": b - c,
                "fresh_gain": a - c,
                "replay_gain": a - b,
                "retained": (a - b) / (a - c),
                "familiar_replay_advantage": fresh("familiar")
                - r["replay"]["familiar"],
                "fresh_replica_gap": abs(
                    r["fresh"]["validation"] - r["replica"]["validation"]
                ),
                "rare_interaction": r["replay"]["rare"]
                - fresh("rare")
                - r["replay"]["common"]
                + fresh("common"),
            }
        )
    return {
        "per_seed": comparisons,
        "mean": {
            k: statistics.mean(row[k] for row in comparisons)
            for k in comparisons[0]
            if k != "seed"
        },
        "positive": {
            k: sum(row[k] > 0 for row in comparisons)
            for k in comparisons[0]
            if k != "seed"
        },
    }


def report():
    parity = read("torch-parity-expanded.json")
    diffs = [
        abs(delta)
        for record in parity["scores"].values()
        for delta in record["differences"].values()
    ]
    result = {
        "checks": len(diffs),
        "max_abs_bpb": max(diffs),
        "checkpoint_pass": parity["pass"],
    }
    for seed in [42, 43]:
        score = read(f"torch-calibration-{seed}.json")
        assert score["bytes"] == 1043595 and score["steps"] == 32
        result[f"calibration_{seed}_delta"] = (
            score["short"] - read(f"E022-{seed}.json")["short"]["bpb"]
        )
    matched = {
        "A-42": "E005-prefix",
        "A-43": "E011-cooldown",
        "B-42": "E020",
        "B-43": "E021",
        "C-42": "E024-C",
        "D-42": "E024-D",
        "R-42": "E026-R",
        "K-42": "E028-K",
        "U-42": "E028-U",
        "resume": "E005-cooldown",
        "fresh": "E018-fresh",
        "replay": "E018-replay",
    }
    result["training"] = {}
    for key, name in matched.items():
        rows = read(f"torch-{key}-smoke.json")["updates"]
        losses = {}
        for line in (R / f"{name}.log").read_text().splitlines():
            if line.startswith("step="):
                vals = dict(t.split("=", 1) for t in line.split())
                losses[int(vals["step"])] = float(vals["loss"])
            elif re.match(r"^\d+ ", line):
                step, _, loss, *_ = line.split()
                losses[int(step)] = float(loss)
        result["training"][key] = {
            "steps": len(rows),
            "max_abs_loss": max(abs(r["loss"] - losses[r["step"]]) for r in rows),
            "median_targets_per_second_after_first": 8192
            / statistics.median(r["seconds"] for r in rows[1:]),
        }
    old = {}
    for line in (R / "E002.jsonl").read_text().splitlines():
        v = json.loads(line)
        old.setdefault(v["seed"], {"seed": v["seed"]})[v["arm"]] = v
    new = [
        json.loads(line) for line in (R / "torch-replay.jsonl").read_text().splitlines()
    ]
    for row in new:
        for arm in ("fresh", "replica", "replay"):
            assert row["train_bytes"] == old[row["seed"]][arm]["train_bytes"]
    result["historical"] = replay(list(old.values()))
    result["pytorch"] = replay(new)
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))

"""Rescore retained MLX tensors with PyTorch. Run from the repository root."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from sample_efficiency.checkpoint import load_weights
from sample_efficiency.data import DATA, RESULTS, dataset, read, sha
from sample_efficiency.evaluate import evaluate, frozen_state
from sample_efficiency.model import Decoder, suffix


def verify(device, dtype):
    rows, widths = dataset("validation")
    assert rows.shape == (525, 513) and widths[rows[:, 1:]].sum() == 1085549
    f = suffix(rows)
    with np.load(RESULTS / "E019.npz") as data:
        cache = data["cache"]
        np.testing.assert_array_equal(widths[rows[:, 1:]], data["sizes"])
        np.testing.assert_array_equal(f[..., 1].numpy() * 4, cache[..., 1])
        np.testing.assert_array_equal(f[..., 5].numpy(), cache[..., 1] > 0)
        np.testing.assert_allclose(f[..., 6].numpy(), cache[..., 4], atol=1e-7, rtol=0)
    print("All 268800 suffix votes, lengths and eligibility checks passed.", flush=True)
    results = {
        "device": device,
        "torch": str(torch.__version__),
        "dtype": str(dtype),
        "targets": rows.size - len(rows),
        "bytes": 1085549,
        "scores": {},
    }

    def check(label, file, expected, joint=False, seed=None, identity=False):
        start = time.monotonic()
        model = Decoder(joint)
        if file.stem in ("prefix", "constant"):
            assert sha(file) in (RESULTS / "E005-fork.log").read_text()
        load_weights(model, file)
        model.to(device)
        scores = evaluate(
            model,
            rows,
            f,
            device,
            dtype,
            frozen_state(seed, device) if seed else None,
            identity,
        )
        errors = {k: scores[k] - v for k, v in expected.items()}
        assert all(math.isfinite(v) for v in scores.values())
        print(label, scores, "max error", max(map(abs, errors.values())), flush=True)
        results["scores"][label] = {
            "path": str(file),
            "sha256": sha(file),
            "scores": scores,
            "differences": errors,
            "seconds": time.monotonic() - start,
        }

    novelty = read(RESULTS / "E023.json")
    for seed, exp in [(42, "E020"), (43, "E021")]:
        ref = read(RESULTS / (exp + ".json"))["steps"]
        endpoint = ref["3251"]
        a = DATA / "cooldown.safetensors" if seed == 42 else Path(".runs/E011/raw.npy")
        log = RESULTS / ("E005-fork.log" if seed == 42 else "E011-weights.sha256")
        assert sha(a) in log.read_text()
        calib = read(RESULTS / f"E022-{seed}.json")
        check(
            f"A{seed}",
            a,
            dict(
                raw=endpoint["raw"],
                fixed=endpoint["fixed"],
                **{k: calib[k]["bpb"] for k in ["short", "linear", "mlp"]},
                **{
                    key: novelty[str(seed)]["frozen"][key]
                    for key in ("identity", "absent", "mass")
                },
            ),
            seed=seed,
            identity=True,
        )
        for step, record in ref.items():
            b = Path(".runs") / exp / f"gate-{step}.safetensors"
            assert sha(b) == record["sha256"]
            expected = {
                "raw": record["disabled"],
                "fixed": record["joint_fixed"],
                "joint": record["joint"],
            }
            if step == "3251":
                expected.update(
                    {
                        key: novelty[str(seed)]["joint"][key]
                        for key in ("identity", "absent", "mass")
                    }
                )
            check(f"B{seed}-{step}", b, expected, True, identity=step == "3251")
        if seed == 42:
            check(
                "prefix",
                DATA / "prefix.safetensors",
                {k: ref["2601"][k] for k in ("raw", "fixed")},
            )
    check(
        "constant",
        DATA / "constant.safetensors",
        {"raw": read(RESULTS / "E005-summary.json")["scores"]["constant_raw"]},
    )
    assert sha(DATA / "mean.safetensors") in (RESULTS / "E008-fork.log").read_text()
    check(
        "mean",
        DATA / "mean.safetensors",
        {"raw": read(RESULTS / "E008-summary.json")["scores"]["mean_raw"]},
    )
    for key in ["short", "long"]:
        file = Path(".runs/E011") / (key + ".npy")
        assert sha(file) in (RESULTS / "E011-weights.sha256").read_text()
        check(
            key + "43",
            file,
            {"raw": read(RESULTS / "E011-summary.json")["cooldown"][key + "_full"]},
        )
    scores = results["scores"]

    def get(label, key="raw"):
        return scores[label]["scores"][key]

    results["pass"] = (
        all(
            abs(delta) < 0.001
            for r in scores.values()
            for delta in r["differences"].values()
        )
        and get("constant") > get("mean") > get("A42")
        and all(get(f"A{s}", "fixed") > get(f"B{s}-3251", "joint") for s in (42, 43))
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    report = verify(args.device, getattr(torch, args.dtype))
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    raise SystemExit(0 if report["pass"] else 1)

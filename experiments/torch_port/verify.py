"""Rescore retained MLX tensors with PyTorch. Run from the repository root."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from model import Decoder, load_weights, losses, mixture, suffix

DATA = Path(".runs/E005")
RESULTS = Path("results")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def dataset(split, root=DATA):
    if split not in ("train", "validation"):
        raise ValueError(split)
    meta = read(Path("baseline-manifest.json"))
    file = root / (split + ".rows")
    assert sha(file) == meta[split]["sha256"]
    assert sha(root / "tokenizer.json") == meta["tokenizer_sha256"]
    vocab = read(root / "tokenizer.json")["model"]["vocab"]
    widths = np.zeros(8192, dtype=np.int64)
    for token, idx in vocab.items():
        if idx < 8189:
            widths[idx] = len(token)
    rows = np.memmap(file, dtype="<u2", mode="r").reshape(-1, 513)
    return rows, widths


def frozen_logits(z, f, state):
    x = torch.cat((z, f[..., :5] * 8), -1)
    return x @ state["skip"] + (x @ state["hidden"]).tanh() @ state["out"] - 2.944439


def frozen_state(seed, device, path=None):
    if path is None:
        path = RESULTS / f"E022-{seed}.npz"
        assert sha(path) == read(path.with_suffix(".json"))["sha256"]
    with np.load(path) as a:
        return {
            k: torch.tensor(a[k], device=device, dtype=torch.float32) for k in a.files
        }


@torch.no_grad()
def evaluate(model, rows, features, device, dtype, frozen=None, identity=False):
    totals = {}
    absent = correct = 0
    for i in range(0, len(rows), 4):
        ids = torch.tensor(rows[i : i + 4].astype(np.int64), device=device)
        f = features[i : i + 4].to(device)
        y = ids[:, 1:]
        logits, z = model(ids[:, :-1], dtype)
        nll = losses(logits, y)
        scores = {"raw": nll, "fixed": mixture(nll, 0.05 * f[..., 5], f[..., 6])}
        if model.gate is not None:
            scores["joint"] = mixture(nll, model.probability(z, f), f[..., 6])
        if frozen is not None:
            for k in ["short", "linear", "mlp"]:
                l = (
                    frozen_logits(z, f, frozen)
                    if k == "mlp"
                    else torch.cat((z, f[..., :5]), -1) @ frozen[k] - 2.944439
                )
                scores[k] = mixture(nll, l.sigmoid() * f[..., 5], f[..., 6])
        if identity:
            # First occurrence suffices here because validation has no in-row resets.
            x = ids[:, :-1]
            assert not (x[:, 1:] >= 8189).any()
            pos = torch.arange(x.size(1), device=device).expand_as(x)
            first = torch.full((len(ids), 8192), 512, device=device, dtype=x.dtype)
            first.scatter_reduce_(1, x, pos, "amin")
            mask = first.gather(1, y) > pos
            restricted = logits[..., :8189].masked_fill(
                first[:, None, :8189] <= pos[..., None], -torch.inf
            )
            scores["identity"] = losses(restricted, y).masked_fill(~mask, 0)
            # All suffix votes concern visible tokens. On absent targets the
            # gate scales their common mass and cancels in conditional identity.
            native = (
                scores["joint"] if model.gate is not None else scores.get("mlp", nll)
            )
            scores["absent"] = native.masked_fill(~mask, 0)
            scores["mass"] = scores["absent"] - scores["identity"]
            scores["seen"] = native.masked_fill(mask, 0)
            for name in ("raw", "fixed"):
                scores[name + "_absent"] = scores[name].masked_fill(~mask, 0)
            absent += mask.sum().item()
            correct += ((restricted.argmax(-1) == y) & mask).sum().item()
        for k, v in scores.items():
            totals[k] = totals.get(k, 0.0) + v.cpu().double().sum().item()
    report = {k: v / math.log(2) / 1085549 for k, v in totals.items()}
    if identity:
        assert absent == 139510
        report["top1"] = correct / absent
    return report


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

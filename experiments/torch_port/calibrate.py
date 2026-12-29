"""Re-fit E022 linear and nonlinear gates on frozen decoders in PyTorch."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from sample_efficiency.checkpoint import load_weights
from sample_efficiency.data import DATA, dataset
from sample_efficiency.evaluate import evaluate, frozen_logits
from sample_efficiency.metrics import losses, mixture
from sample_efficiency.model import Decoder, suffix


def fit(base, rows, seed, device, steps, deadline):
    rng = np.random.default_rng(seed)
    state = {
        "linear": torch.zeros(517),
        "skip": torch.zeros(517),
        "out": torch.zeros(32),
        "hidden": torch.tensor(rng.normal(size=(517, 32)), dtype=torch.float32)
        / np.sqrt(517.0).item(),
    }
    state = {k: torch.nn.Parameter(v.to(device)) for k, v in state.items()}
    models = [[state["linear"]], [state[k] for k in ("skip", "hidden", "out")]]
    opts = [torch.optim.Adam(params, betas=(0.9, 0.95)) for params in models]
    for j in range(1, steps + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("calibration allowance reached")
        batch = rows[(j - 1) * 16 : j * 16]
        features = suffix(batch).to(device)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for i in range(0, 16, 4):
            ids = torch.tensor(batch[i : i + 4].astype(np.int64), device=device)
            f = features[i : i + 4]
            with torch.no_grad():
                logits, z = base(ids[:, :-1], torch.bfloat16)
                nll = losses(logits, ids[:, 1:])
            linear = torch.cat((z, f[..., :5]), -1) @ state["linear"] - 2.944439
            for raw in (linear, frozen_logits(z, f, state)):
                g = raw.sigmoid() * f[..., 5]
                (mixture(nll, g, f[..., 6]).sum() / 8192).backward()
        for opt, params, lr in zip(opts, models, (0.0003, 0.001)):
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = lr * (1 - 0.9 * max(j - 2601, 0) / 650)
            opt.step()
        if j == 32:
            state["short"] = state["linear"].detach().clone()
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[42, 43], required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--steps", type=int, choices=[32, 3251], required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument(
        "--base", type=Path, help="native A checkpoint, defaults to retained MLX model"
    )
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if (
        args.save == args.output
        or args.output.exists()
        or (args.save and args.save.exists())
    ):
        p.error("refusing to overwrite outputs")
    deadline = time.monotonic() + args.seconds
    train, widths = dataset("train", args.data)
    valid, _ = dataset("validation", args.data)
    model = Decoder()
    load_weights(
        model,
        args.base
        or (
            DATA / "cooldown.safetensors"
            if args.seed == 42
            else Path(".runs/E011/raw.npy")
        ),
    )
    model.requires_grad_(False).to(args.device)
    params = fit(model, train, args.seed, args.device, args.steps, deadline)
    report = evaluate(model, valid, suffix(valid), args.device, torch.bfloat16, params)
    report.update(
        seed=args.seed,
        steps=args.steps,
        device=args.device,
        bytes=int(widths[train[: args.steps * 16, 1:]].sum()),
    )
    print(report, flush=True)
    if args.save:
        with args.save.open("xb") as f:
            np.savez(f, **{k: v.detach().cpu().numpy() for k, v in params.items()})
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)

"""One reproducible decoder experiment. Run in sample-efficiency/."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from model import Decoder, load_weights, losses, mixture, suffix
from verify import (
    DATA,
    RESULTS,
    dataset,
    evaluate,
    frozen_logits,
    frozen_state,
    read,
    sha,
)


def rate(step, schedule):
    if step <= 2601:
        return 0.0003 * min(1.0, step / (15481 * 0.02))
    j = step - 2601
    if schedule == "constant":
        return 0.0003
    if schedule == "mean":
        return 0.107115 / 650
    if schedule == "step":
        return 0.0003 if j <= 324 else 0.000165 if j == 325 else 0.00003
    if schedule == "two-drop":
        return 0.0003 if j <= 149 else 0.000165 if j <= 500 else 0.00003
    return 0.00003 + 0.00027 * (650 - j) / 650


@torch.no_grad()
def initialize(model, seed, mlx_init=False):
    # Reset here so adding the optional gate cannot alter the backbone RNG stream.
    if mlx_init:
        import mlx.core as mx

        mx.random.seed(seed)
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        if name == "gate.weight":
            p.zero_()
        elif p.ndim == 1:
            p.fill_(1)
        else:
            std = 0.005 if name.endswith(("out.weight", "down.weight")) else 0.02
            if mlx_init:
                p.copy_(
                    torch.from_numpy(
                        np.array(mx.random.normal(tuple(p.shape), scale=std))
                    )
                )
            else:
                p.normal_(std=std)


def optimizer(model):
    decay, other = [], []
    for name, p in model.named_parameters():
        (
            decay
            if p.ndim == 2 and name not in ("embed.weight", "gate.weight")
            else other
        ).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.03125},
            {"params": other, "weight_decay": 0.0},
        ],
        lr=0.0003,
        betas=(0.9, 0.95),
        eps=1e-8,
        foreach=False,
    )


def ordering(tail):
    order = np.arange(52016)
    if tail != "original":
        order[41616:] = read(RESULTS / "E018-sample.json")[tail]["indices"]
    return order


def permute(weights, arm, rows, f, rng):
    flat = weights.reshape(-1)
    if arm == "D":
        return rng.permutation(flat).reshape(weights.shape)
    if arm == "K":
        keep = f[..., 6].numpy() > 0
    elif arm == "R":
        keep = np.zeros_like(weights, dtype=bool)
        for mask, row in zip(keep, rows.tolist()):
            seen = set()
            for t, x in enumerate(row[:-1]):
                if x >= 8189:
                    seen.clear()
                else:
                    seen.add(x)
                mask[t] = row[t + 1] in seen
    else:
        raise ValueError(arm)
    out = weights.copy()
    assert np.all(weights[~keep] == 1)
    out[keep] = rng.permutation(weights[keep])
    return out


def update(model, opt, rows, lr, dtype, arm, teacher=None, given=None):
    device = model.embed.weight.device
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    ids = torch.tensor(rows.astype(np.int64), device=device)
    features = suffix(rows).to(device) if arm in ("B", "C", "U") else None
    total = torch.zeros((), device=device)
    used = []
    for i in range(0, 16, 4):
        x, y = ids[i : i + 4, :-1], ids[i : i + 4, 1:]
        f = features[i : i + 4] if features is not None else None
        logits, z = model(x, dtype)
        nll = losses(logits, y)
        if arm == "B":
            nll = mixture(nll, model.probability(z, f), f[..., 6])
        elif arm != "A":
            if arm == "C":
                with torch.no_grad():
                    frozen, state = teacher
                    hidden = frozen(x, dtype)[1]
                    odds = f[..., 6] * frozen_logits(hidden, f, state).exp()
                    p = (-nll.detach()).exp()
                    w = p / (p + odds)
                    used.append(w)
            elif arm == "U":
                w = torch.where(f[..., 6] > 0, 0.4, 1.0)
            else:
                w = torch.tensor(given[i : i + 4], device=device)
            nll = nll * w
        loss = nll.sum() / 8192
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    if not torch.isfinite(total):
        raise FloatingPointError("loss")
    opt.step()
    return total.item(), norm.item(), torch.cat(used).cpu().numpy() if used else None


def load_prefix(model, opt):
    from safetensors import safe_open

    path = DATA / "prefix.safetensors"
    assert (
        sha(path) == (RESULTS / "E005-fork.log").read_text().splitlines()[0].split()[1]
    )
    load_weights(model, path)
    with safe_open(str(path), framework="pt", device="cpu") as src:
        assert int(src.metadata()["step"]) == 2601
        for i, p in enumerate(model.parameters()):
            opt.state[p] = {
                "step": torch.tensor(2601.0),
                "exp_avg": src.get_tensor(str(50 + i)).to(p.device).clone(),
                "exp_avg_sq": src.get_tensor(str(100 + i)).to(p.device).clone(),
            }


def run(args):
    started = time.monotonic()
    dtype = getattr(torch, args.dtype)
    rows, widths = dataset("train", args.data)
    idx = ordering(args.tail)
    valid, _ = dataset("validation", args.data)
    assert widths[valid[:, 1:]].sum() == 1085549
    model = Decoder(args.arm == "B")
    initialize(model, args.seed, args.mlx_init)
    model.to(args.device)
    opt = optimizer(model)
    if args.prefix:
        load_prefix(model, opt)
    teacher = given = out = None
    if args.arm == "C":
        base = Decoder()
        load_weights(
            base,
            args.teacher
            or (
                DATA / "cooldown.safetensors"
                if args.seed == 42
                else Path(".runs/E011/raw.npy")
            ),
        )
        teacher = (
            base.to(args.device).requires_grad_(False),
            frozen_state(args.seed, args.device, args.gates),
        )
        if args.weights:
            out = np.lib.format.open_memmap(
                args.weights, mode="w+", dtype="f", shape=(args.steps, 16, 512)
            )
    elif args.arm in ("D", "R", "K"):
        given = np.load(args.weights, mmap_mode="r")
        assert given.shape == (args.steps, 16, 512)
        rng = np.random.default_rng({"D": 2401, "R": 2601, "K": 2701}[args.arm])
    start = 2601 if args.prefix else 0
    count = int(widths[rows[idx[: 16 * start], 1:]].sum())
    report = {"config": vars(args), "torch": str(torch.__version__), "updates": []}
    averages = {}
    for step in range(start + 1, args.steps + 1):
        now = time.monotonic()
        if now - started >= args.seconds:
            raise TimeoutError("Training allowance reached")
        batch = rows[idx[(step - 1) * 16 : step * 16]]
        count += int(widths[batch[:, 1:]].sum())
        if count > 105966473:
            raise RuntimeError("byte ceiling")
        w = (
            permute(given[step - 1], args.arm, batch, suffix(batch), rng)
            if given is not None
            else None
        )
        lr = rate(step, args.schedule)
        loss, norm, used = update(model, opt, batch, lr, dtype, args.arm, teacher, w)
        if out is not None:
            out[step - 1] = used
        if args.averages:
            for stride in (50, 100):
                if 3251 - step in range(0, 6 * stride, stride):
                    for name, p in model.named_parameters():
                        key = (stride, name)
                        if key not in averages:
                            averages[key] = torch.zeros_like(p)
                        averages[key].add_(p.detach() / 6)
        if args.device == "mps":
            torch.mps.synchronize()
        elif args.device.startswith("cuda"):
            torch.cuda.synchronize()
        stats = {
            "step": step,
            "lr": lr,
            "loss": loss,
            "norm": norm,
            "bytes": count,
            "seconds": time.monotonic() - now,
        }
        report["updates"].append(stats)
        if step <= start + 5 or step % 100 == 0 or step == args.steps:
            print(stats, flush=True)
    report["targets"] = args.steps * 8192
    report["unique_row_bytes"] = int(
        sum(
            widths[rows[part, 1:]].sum()
            for part in np.array_split(np.unique(idx[: 16 * args.steps]), 16)
        )
    )
    if args.steps == 3251:
        assert count == 105960372
    if args.save:
        with args.save.open("xb") as handle:
            torch.save(model.state_dict(), handle)
    if not args.skip_eval:
        f = suffix(valid)
        report["validation"] = evaluate(
            model, valid, f, args.device, dtype, identity=True
        )
        if args.averages:
            raw = {k: p.detach().clone() for k, p in model.named_parameters()}
            for stride in (50, 100):
                for alpha in (0.5, 1.0):
                    model.load_state_dict(
                        {k: v.lerp(averages[stride, k], alpha) for k, v in raw.items()}
                    )
                    report[f"average_{stride}_{alpha}"] = evaluate(
                        model, valid, f, args.device, dtype
                    )
    report["seconds"] = time.monotonic() - started
    print(report.get("validation"), flush=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, default=str, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=list("ABCDRKU"), required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", required=True)
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3251)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--mlx-init", action="store_true")
    p.add_argument(
        "--prefix", action="store_true", help="restore E005 step 2601 and Adam state"
    )
    p.add_argument(
        "--schedule",
        choices=["linear", "constant", "mean", "step", "two-drop"],
        default="linear",
    )
    p.add_argument(
        "--tail", choices=["original", "fresh", "replay"], default="original"
    )
    p.add_argument("--averages", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--save", type=Path)
    p.add_argument(
        "--teacher", type=Path, help="A checkpoint to supply frozen hidden states for C"
    )
    p.add_argument("--gates", type=Path, help="matching fitted .npz from calibrate.py")
    p.add_argument("--weights", type=Path, help="C output or D/R/K input, .npy")
    args = p.parse_args()
    if not (2601 if args.prefix else 0) < args.steps <= 3251 or args.seconds <= 0:
        p.error("invalid training limits")
    if args.prefix and (args.arm != "A" or args.seed != 42 or args.mlx_init):
        p.error("prefix is only for A42 with no separate initialization")
    if args.averages and (args.steps != 3251 or args.skip_eval):
        p.error("averages require full run and scoring")
    if args.arm in "CDRK" and (args.seed not in [42, 43] or args.tail != "original"):
        p.error("teacher controls need the original rows and seed 42 or 43")
    if args.arm in "DRK" and not args.weights:
        p.error("supply the paired C weights")
    if (args.teacher or args.gates) and (
        args.arm != "C" or not (args.teacher and args.gates)
    ):
        p.error("supply both teacher and gates for C")
    if args.weights and args.arm not in "CDRK":
        p.error("weights only for C/D/R/K")
    if args.arm == "C" and args.weights and args.weights.suffix != ".npy":
        p.error("use .npy for C weight streams")
    if args.save and args.save.suffix != ".pt":
        p.error("use .pt for native checkpoints")
    files = [
        x
        for x in (args.output, args.save, args.weights if args.arm == "C" else None)
        if x
    ]
    if len(set(files)) != len(files):
        p.error("use distinct outputs")
    for file in files:
        if file and file.exists():
            p.error(f"refusing to overwrite {file}")
    run(args)

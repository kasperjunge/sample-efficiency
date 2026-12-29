"""Build the alternate LR policy in isolation with the same native operator library."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("trainer", type=Path)
parser.add_argument("--mean", action="store_true")
args = parser.parse_args()
arm = "mean" if args.mean else "cooldown"
trainer = args.trainer.resolve()
out = Path(".runs/E005") / (arm + "-build")
out.mkdir(parents=True, exist_ok=False)
(out / "lib").mkdir()
for lib in ["libtrainer.a", "libmlx.dylib", "libjaccl.dylib"]:
    subprocess.run(["cp", "-c", trainer / "lib" / lib, out / "lib" / lib], check=True)
(out / "package.blood").write_bytes((trainer / "package.blood").read_bytes())
original = (trainer / "main.blood").read_text()
needle = "    let progress = step.to_f64() / horizon.to_f64()"
assert original.count(needle) == 1
patched = original.replace(
    needle,
    """    if horizon == 15481 && step > 2601 {
        if step >= 3251 { return 0.00003 }
        return 0.00003 + 0.00027 * (3251 - step).to_f64() / 650.0
    }
"""
    + needle,
)
patched += """
test "short cooldown at fixed prefix" {
    assert rate(2601,15481) == 0.0003
    assert rate(2602,15481) < 0.0003
    assert rate(2926,15481) > 0.00016499
    assert rate(2926,15481) < 0.00016501
    assert rate(3251,15481) == 0.00003
}
"""
if args.mean:
    patched = original.replace(
        needle,
        """    if horizon == 15481 && step > 2601 { return 0.0001647923076923077 }
"""
        + needle,
    )
    patched += """
test "flat mean rate" {
    assert rate(2601,15481) == 0.0003
    assert rate(2602,15481) == rate(3251,15481)
    assert rate(3251,15481) == 0.0001647923076923077
}
"""
(out / "main.blood").write_text(patched)
env = {**os.environ, "PATH": str(Path.home() / ".blood") + ":" + os.environ["PATH"]}
for command in (["check"], ["test", "--engine", "vm"], ["build", "--release"]):
    subprocess.run(["blood", *command], cwd=out, env=env, check=True)
(out / "lib/mlx.metallib").symlink_to(trainer / "lib/mlx.metallib")
paths = [
    "main.blood",
    "backend.cpp",
    "lib/libtrainer.a",
    "lib/libmlx.dylib",
    "train",
    "model.py",
]
hashes = {p: hashlib.sha256((trainer / p).read_bytes()).hexdigest() for p in paths}
for p in ("train", "main.blood"):
    hashes[arm + "/" + p] = hashlib.sha256((out / p).read_bytes()).hexdigest()
Path("results/E008-build.json" if args.mean else "results/E005-build.json").write_text(
    json.dumps(hashes, indent=2) + "\n"
)

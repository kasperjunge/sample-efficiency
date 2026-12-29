"""Generate an isolated MLX trainer from the pinned baseline."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from fork import sha

trainer = Path(sys.argv[1]).resolve()
replica = sys.argv[2:] == ["--replicate"]
work = Path(".runs/E021" if replica else ".runs/E020")
work.mkdir(exist_ok=True)
builds = json.loads(Path("results/E005-build.json").read_text())
for name in ("model.py", "backend.cpp", "lib/libmlx.dylib"):
    assert sha(trainer / name) == builds[name]
for name in ("manifest.json", "tokenizer.json", "train.rows", "validation.rows"):
    if not (work / name).exists():
        (work / name).symlink_to("../E005/" + name)
manifest = json.loads((work / "manifest.json").read_text())
for name in ("train", "validation"):
    assert sha(work / (name + ".rows")) == manifest[name]["sha256"]
assert sha(work / "tokenizer.json") == manifest["tokenizer_sha256"]
source = (trainer / "backend.cpp").read_text()
if replica:
    assert source.count("random::seed(42);") == 1
    source = source.replace("random::seed(42);", "random::seed(43);")
    assert source == Path(".runs/E011/backend.cpp").read_text()
for old, new in [
    (
        "args.push_back(slice(row,{0,1},{rows,pitch}));",
        """args.push_back(slice(row,{0,1},{rows,pitch}));
        auto f=features(x,rows,length);
        args.emplace_back(f.data(),Shape{rows*length,7});""",
    ),
    (
        "for (int i=0; i<2*count; ++i)",
        "state.push_back(zeros({517})); ++count; params+=517; for (int i=0; i<2*count; ++i)",
    ),
    ("i=1; i<count; ++i", "i=1; i<count-1; ++i"),
    (
        "return sum(logsumexp(logits,1,true)-truth)/array(float(rows*length*passes));",
        """auto f=args[count+2];
                auto X=concatenate({astype(z,float32),slice(f,{0,0},{rows*length,5})},1);
                auto gate=sigmoid(matmul(X,reshape(args[count-1],{517,1}))-array(2.944439f))*slice(f,{0,5},{rows*length,6});
                auto q=slice(f,{0,6},{rows*length,7});
                auto p=exp(truth-logsumexp(logits,1,true));
                return -sum(log(maximum((array(1.f)-gate)*p+gate*q,array(1e-30f))))/array(float(rows*length*passes));""",
    ),
]:
    assert source.count(old) == 1
    source = source.replace(old, new)
(work / "backend.cpp").write_text(source)
subprocess.run(
    [
        "xcrun",
        "clang++",
        *(["-DENDPOINT_ONLY"] if replica else []),
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-I" + str(work),
        "-isystem",
        str(trainer / ".mlx/mlx/include"),
        "experiments/schedule/gate.cpp",
        "-L" + str(trainer / "lib"),
        "-lmlx",
        "-Wl,-rpath," + str(trainer / "lib"),
        "-o",
        str(work / "train"),
    ],
    check=True,
)
data = (work / "validation.rows").read_bytes()
start = time.monotonic()
f = np.frombuffer(
    subprocess.check_output([work / "train", "features"], input=data), dtype="<f4"
).reshape(-1, 512, 7)
elapsed = time.monotonic() - start
h, k, r, rs, s, ss = np.load("results/E019.npz")["cache"].transpose(2, 0, 1)
np.testing.assert_array_equal(f[:, :, 1] * 4, k)
np.testing.assert_array_equal(f[:, :, 5], k > 0)
np.testing.assert_allclose(f[:, :, 6], s, atol=1e-7)
print(k.size, elapsed, elapsed * 16 / len(k))

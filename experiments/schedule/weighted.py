"""E024 through E028. Pipe exact per-token weights and final parameters through RAM."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from frozen_gate import gate
from gate_eval import baseline_weights, batches, features, results, sha
from novelty import score
from tokenizers import Tokenizer

consolidate = sys.argv[3:] == ["--consolidate"]
copy_shuffle = sys.argv[3:] == ["--copyable"]
replica = copy_shuffle or sys.argv[3:] == ["--replicate"]
repeat = consolidate or copy_shuffle or sys.argv[3:] == ["--repeat"]
seed = 43 if replica else 42
root = Path(
    ".runs/E028"
    if consolidate
    else ".runs/E027"
    if copy_shuffle
    else ".runs/E026"
    if repeat
    else ".runs/E025"
    if replica
    else ".runs/E024"
)


def build(trainer):
    root.mkdir(exist_ok=True)
    for name in ("train.rows", "validation.rows", "manifest.json", "tokenizer.json"):
        if not (root / name).exists():
            (root / name).symlink_to("../E005/" + name)
    ref = json.loads((results / "E005-build.json").read_text())
    for name in ("backend.cpp", "lib/libmlx.dylib"):
        assert sha(trainer / name) == ref[name]
    source = (trainer / "backend.cpp").read_text()
    if replica:
        assert source.count("random::seed(42);") == 1
        source = source.replace("random::seed(42);", "random::seed(43);")
        assert source == Path(".runs/E011/backend.cpp").read_text()
    for old, new in [
        (
            "array loss(const Arrays& args)",
            "Arrays used; Arrays loss(const Arrays& args)",
        ),
        (
            "return sum(logsumexp(logits,1,true)-truth)/array(float(rows*length*passes));",
            """auto nll=logsumexp(logits,1,true)-truth;
                auto p=exp(-nll);
                auto u=args[count+2];
                auto weight=stop_gradient(shuffled ? u : p/(p+u));
                return {sum(weight*nll)/array(float(rows*length*passes)),weight};""",
        ),
        ("return Arrays{loss(a)};", "return loss(a);"),
        ("g.push_back(value);", "g.push_back(value[1]); g.push_back(value[0]);"),
        ("Arrays accum;", "Arrays accum; used.clear();"),
        (
            "inputs(args,ids,p);\n            auto g",
            """inputs(args,ids,p);
            args.emplace_back(supplied+p*rows*length,Shape{rows*length,1});
            auto g""",
        ),
        ("g.pop_back();", "g.pop_back(); used.push_back(g.back()); g.pop_back();"),
        ("eval(next);", "eval(next); eval(used);"),
    ]:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    (root / "backend.cpp").write_text(source)
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-O3",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-I" + str(root),
            "-isystem",
            str(trainer / ".mlx/mlx/include"),
            "experiments/schedule/weighted.cpp",
            "-L" + str(trainer / "lib"),
            "-lmlx",
            "-Wl,-rpath," + str(trainer / "lib"),
            "-o",
            str(root / "train"),
        ],
        check=True,
    )


def teacher(train, w, deadline):
    path = results / f"E022-{seed}.npz"
    assert sha(path) == json.loads(path.with_suffix(".json").read_text())["sha256"]
    state = np.load(path)
    params = [state[k] for k in ("skip", "hidden", "out")]
    odds = np.empty((len(train), 512), dtype="f")
    for i in range(0, len(train), 512):
        assert time.time() < deadline
        block = train[i : i + 512]
        f = features(block)
        for t, (_, x) in enumerate(batches(w, block, f)):
            _, z, _ = gate(params, x.reshape(-1, 517))
            q = f[t * 4 : t * 4 + 4, :, 6]
            part = q * np.exp(z.reshape(q.shape))
            assert np.array_equal(part > 0, q > 0)
            odds[i + t * 4 : i + t * 4 + 4] = part
        if i % 5120 == 0:
            print("teacher rows", i + len(block), flush=True)
    assert np.isfinite(odds).all() and odds.min() >= 0
    return odds.reshape(-1, 8192)


def seen_mask(rows):
    seen = np.zeros((len(rows), 512), dtype=bool)
    for i, row in enumerate(rows):
        history = set()
        ids = row.tolist()
        for t, x in enumerate(ids[:-1]):
            if x >= 8189:
                history.clear()
            else:
                history.add(x)
            seen[i, t] = ids[t + 1] in history
    return seen


def train_arm(arm, source, deadline, shapes, seen=None):
    rng = np.random.default_rng(2701 if arm == "K" else 2601 if repeat else 2401)
    weights = np.empty_like(source)
    logfile = results / f"{root.name}-{arm}.log"
    with logfile.open("xb") as log:
        proc = subprocess.Popen(
            ["./train", str(deadline), "D" if arm in ("R", "K", "U") else arm],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        )
        try:
            for j, u in enumerate(source):
                assert time.time() < deadline
                if arm in ("R", "K"):
                    m = seen[j]
                    given = u.copy()
                    given[m] = rng.permutation(u[m])
                    assert np.all(given[~m] == 1)
                    # Compare totals in canonical order to avoid reduction roundoff.
                    assert np.sort(given).sum(dtype=float) == np.sort(u).sum(
                        dtype=float
                    )
                else:
                    given = u if arm in ("C", "U") else rng.permutation(u)
                proc.stdin.write(given.tobytes())
                proc.stdin.flush()
                weights[j] = np.frombuffer(proc.stdout.read(8192 * 4), dtype="f")
                a = weights[j]
                assert np.isfinite(a).all() and 0 <= a.min() <= a.max() <= 1
                if arm == "C":
                    assert np.all(a[u == 0] == 1) and np.all(
                        a[u > 0] <= 1 / (1 + u[u > 0]) + 1e-6
                    )
                else:
                    assert np.array_equal(a, given) and np.array_equal(
                        np.sort(a), np.sort(u)
                    )
            payload = proc.stdout.read(26747392 * 4)
            assert len(payload) == 26747392 * 4 and proc.wait(timeout=30) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    logs = np.loadtxt(logfile, skiprows=1)
    ref = np.loadtxt(results / ("E021.log" if replica else "E020.log"), skiprows=1)
    np.testing.assert_array_equal(logs[:, :2], ref[:, :2])
    assert np.isfinite(logs).all()
    vec = np.frombuffer(payload, dtype="f")
    assert np.isfinite(vec).all()
    w = []
    i = 0
    for shape in shapes:
        n = int(np.prod(shape))
        w.append(mx.array(vec[i : i + n].reshape(shape)).astype(mx.bfloat16))
        i += n
    assert i == vec.size
    return w, weights, hashlib.sha256(payload).hexdigest()


def main(trainer, deadline):
    build(trainer)
    manifest = json.loads((root / "manifest.json").read_text())
    for name in ("train", "validation"):
        assert sha(root / (name + ".rows")) == manifest[name]["sha256"]
    assert sha(root / "tokenizer.json") == manifest["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    sizes = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0] * 3)
    train = np.memmap(
        root / "train.rows", mode="r", dtype="<u2", shape=(3251 * 16, 513)
    )
    assert sizes[train[:, 1:]].sum() == 105960372
    val = np.fromfile(root / "validation.rows", dtype="<u2").reshape(525, 513)
    size = sizes[val[:, 1:]]
    valid = size > 0
    assert size.sum() == 1085549
    absent = valid & (np.load(results / "E019.npz")["cache"][:, :, 2] == 0)
    # Zero activation disables copying for every prediction in E023's scorer.
    off = np.zeros((len(val), 512, 7), dtype="f")
    seen = None
    if repeat:
        np.testing.assert_array_equal(seen_mask(val), valid & ~absent)
        seen = seen_mask(train).reshape(-1, 8192)
    if replica or repeat:
        cache = np.load(results / "E019.npz")
        f = features(val)
        np.testing.assert_array_equal(f[:, :, 5], cache["cache"][:, :, 1] > 0)
        np.testing.assert_allclose(f[:, :, 6], cache["cache"][:, :, 4], atol=1e-7)
        g = 0.05 * (cache["cache"][:, :, 1] > 0)
        q = cache["cache"][:, :, 4]
        assert not q[absent].any()

        def fixed(nll):
            return -np.log((1 - g) * np.exp(-nll) + g * q)

        expected = json.loads((results / f"E022-{seed}.json").read_text())["fixed"]
        assert (
            abs(
                fixed(cache[str(seed)])[valid].sum() / np.log(2) / size.sum() - expected
            )
            < 1e-7
        )
    start = time.monotonic()
    base = baseline_weights(seed)
    shapes = [v.shape for v in base]
    u = teacher(train, base, deadline)
    report = {
        "teacher_seconds": time.monotonic() - start,
        "copyable": float((u > 0).mean()),
    }
    if repeat:
        assert np.all(u[~seen] == 0)
        report["seen_fraction"] = float(seen.mean())
    source = u
    arms = (
        ("C", "K", "U")
        if consolidate
        else ("C", "R", "K")
        if copy_shuffle
        else ("C", "R" if repeat else "D")
    )
    for arm in arms:
        print("training", arm, flush=True)
        start = time.monotonic()
        if arm == "U":
            # Use only the observed prefix and target. No teacher probabilities.
            source = np.ones((3251, 8192), dtype=np.float32)
            for i in range(0, len(train), 512):
                assert time.time() < deadline
                block = train[i : i + 512]
                votes = features(block)[:, :, 6]
                source.reshape(-1, 512)[i : i + len(block)][votes > 0] = np.float32(0.4)
            assert np.array_equal(source < 1, u > 0)
            report["mask_seconds"] = time.monotonic() - start
        model, weights, digest = train_arm(
            arm, source, deadline, shapes, (u > 0) if arm == "K" else seen
        )
        elapsed = time.monotonic() - start
        loss, mass, identity, correct, binary = score(
            model, [np.zeros(517)], val, off, absent, deadline
        )

        def bits(x, mask):
            return float(x[mask].sum() / np.log(2) / size.sum())

        stats = {
            "seconds": elapsed,
            "model_sha256": digest,
            "weights_sha256": hashlib.sha256(weights).hexdigest(),
            "mean_weight": float(weights.mean(dtype=float)),
            "copyable_weight": float(weights[u > 0].mean(dtype=float)),
            "other_weight": float(weights[u == 0].mean(dtype=float)),
            "overall": bits(loss, valid),
            "identity": bits(identity, absent),
            "top1": float(correct[absent].mean()),
            "seen": bits(loss, valid & ~absent),
            "absent_mass": bits(mass, absent),
            "binary": bits(binary, valid),
        }
        np.testing.assert_allclose(
            stats["overall"], stats["seen"] + stats["identity"] + stats["absent_mass"]
        )
        if repeat:
            assert np.all(weights[~seen] == 1)
            stats.update(
                seen_noncopy_weight=float(weights[seen & (u == 0)].mean(dtype=float)),
                absent_weight=float(weights[~seen].mean(dtype=float)),
                seen_weight=float(weights[seen].mean(dtype=float)),
            )
        if replica or repeat:
            adjusted = fixed(loss)
            assert np.isfinite(adjusted).all()
            np.testing.assert_allclose(
                adjusted[absent], loss[absent] - np.log1p(-g[absent]), atol=1e-8
            )
            stats.update(
                fixed=bits(adjusted, valid),
                fixed_seen=bits(adjusted, valid & ~absent),
                fixed_absent=bits(adjusted, absent),
                rows_improved=int((((loss - adjusted) * valid).sum(1) > 0).sum()),
            )
            np.save(
                results / f"{root.name}-{arm}.npy",
                loss.astype(np.float32) if consolidate else loss,
            )
        if arm == "K" or (copy_shuffle and arm == "R"):
            assert hashlib.sha256(source).hexdigest() == report["C"]["weights_sha256"]
            stats["changed_fraction"] = float((weights != source).mean())
            stats["copyable_correlation_to_C"] = float(
                np.corrcoef(weights[u > 0], source[u > 0])[0, 1]
            )
            if arm == "K":
                assert np.all(weights[u == 0] == 1)
        report[arm] = stats
        print(arm, stats, flush=True)
        (results / f"{root.name}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        if arm == "C":
            source = weights


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]))

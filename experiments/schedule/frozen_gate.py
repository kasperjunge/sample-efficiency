"""E022. Stream frozen decoder outputs through two independent gate optimizers."""

import json
import sys
import time

import numpy as np
from gate_eval import baseline_weights, batches, features, offset, results, sha, work
from tokenizers import Tokenizer


def init(seed):
    rng = np.random.default_rng(seed)
    return [np.zeros(517)], [
        np.zeros(517),
        rng.normal(size=(517, 32)).astype("f") / np.float32(np.sqrt(517)),
        np.zeros(32, dtype="f"),
    ]


def gate(params, x):
    if len(params) == 1:
        return x, x @ params[0] - offset, None
    x = x.copy()
    x[:, 512:] *= 8
    h = np.tanh(x @ params[1])
    return x, x @ params[0] + h @ params[2] - offset, h


def gradients(params, x, p, q):
    x, z, h = gate(params, x)
    g = 1 / (1 + np.exp(-z.astype(float)))
    d = (g * (1 - g) * (p - q) / ((1 - g) * p + g * q) / 8192).astype(params[0].dtype)
    grad = [x.T @ d]
    if h is not None:
        grad.extend([x.T @ ((d[:, None] * params[2]) * (1 - h * h)), h.T @ d])
    return grad


def fit(w, rows, seed, deadline):
    models = init(seed)
    states = [
        [(np.zeros_like(a), np.zeros_like(a)) for a in params] for params in models
    ]
    start = time.monotonic()
    j = 0
    for i in range(0, len(rows), 512):
        assert time.time() < deadline
        block = rows[i : i + 512]
        f = features(block)
        stream = batches(w, block, f)
        for t in range(0, len(block), 16):
            assert time.time() < deadline
            losses, inputs = zip(*(next(stream) for _ in range(4)), strict=True)
            j += 1
            sub = f[t : t + 16]
            active = sub[:, :, 5] > 0
            x = np.concatenate(inputs)[active]
            p = np.exp(-np.concatenate(losses)[active])
            q = sub[:, :, 6][active].astype(float)
            for params, state, rate in zip(
                models, states, [0.0003, 0.001], strict=True
            ):
                lr = rate * (1 - 0.9 * max(j - 2601, 0) / 650)
                grads = gradients(params, x, p, q)
                norm = max(1, np.sqrt(sum((a * a).sum() for a in grads)))
                for a, (m, v), grad in zip(params, state, grads, strict=True):
                    grad /= norm
                    m *= 0.9
                    m += 0.1 * grad
                    v *= 0.95
                    v += 0.05 * grad**2
                    a -= lr * (m / (1 - 0.9**j)) / (np.sqrt(v / (1 - 0.95**j)) + 1e-8)
            if j == 32:
                short = models[0][0].copy()
            if j % 100 == 0 or j in (32, 3251):
                print(
                    seed,
                    j,
                    round(time.monotonic() - start, 2),
                    *[round(float(np.linalg.norm(m[0])), 5) for m in models],
                    flush=True,
                )
    assert j == 3251
    return short, models, time.monotonic() - start


def evaluate(w, rows, size, seed, params):
    f = features(rows)
    cache = np.load(results / "E019.npz")
    seen = cache["cache"][:, :, 2] > 0
    np.testing.assert_allclose(f[:, :, 6], cache["cache"][:, :, 4], atol=1e-7)
    values = {name: [] for name in params}
    losses = []
    for i, (loss, x) in enumerate(batches(w, rows, f)):
        losses.append(loss)
        for name, model in params.items():
            _, z, _ = gate(model, x.reshape(-1, 517))
            values[name].append(1 / (1 + np.exp(-z.astype(float).reshape(loss.shape))))
    loss = np.concatenate(losses)
    np.testing.assert_allclose(loss, cache[str(seed)], atol=1e-5)
    valid = size > 0
    active = f[:, :, 5] > 0

    def bits(a, mask=valid):
        return float(a[mask & valid].sum() / np.log(2) / size.sum())

    def mix(g):
        return -np.log((1 - g) * np.exp(-loss) + g * f[:, :, 6])

    ref = json.loads(
        (results / ("E020.json" if seed == 42 else "E021.json")).read_text()
    )["steps"]["3251"]
    fixed = mix(0.05 * active)
    assert abs(bits(fixed) - ref["fixed"]) < 1e-7
    out = {"fixed": bits(fixed), "joint": ref["joint"]}
    for name, parts in values.items():
        g = np.concatenate(parts) * active
        score = mix(g)
        assert np.isfinite(score).all()
        delta = fixed - score
        out[name] = {
            "bpb": bits(score),
            "gap_to_joint": bits(score) - ref["joint"],
            "seen_saved": bits(delta, seen),
            "absent_saved": bits(delta, ~seen),
            "rows_won": int(((delta * valid).sum(1) > 0).sum()),
            "mean_active": float(g[valid & active].mean()),
        }
    assert abs(out["short"]["bpb"] - ref["calibrated"]) < 1e-6
    return out


def main(deadline):
    manifest = json.loads((work / "manifest.json").read_text())
    for name in ("train", "validation"):
        assert sha(work / (name + ".rows")) == manifest[name]["sha256"]
    assert sha(work / "tokenizer.json") == manifest["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(work / "tokenizer.json"))
    widths = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0] * 3)
    train = np.memmap(
        work / "train.rows", mode="r", dtype="<u2", shape=(3251 * 16, 513)
    )
    val = np.fromfile(work / "validation.rows", dtype="<u2").reshape(525, 513)
    size = widths[val[:, 1:]]
    assert size.sum() == 1085549 and widths[train[:, 1:]].sum() == 105960372
    for seed in (42, 43):
        path = results / f"E022-{seed}.npz"
        assert not path.exists()
        w = baseline_weights(seed)
        short, (linear, mlp), elapsed = fit(w, train, seed, deadline)
        np.savez(
            path, short=short, linear=linear[0], skip=mlp[0], hidden=mlp[1], out=mlp[2]
        )
        saved = np.load(path)
        params = {key: [saved[key]] for key in ("short", "linear")}
        params["mlp"] = [saved[k] for k in ("skip", "hidden", "out")]
        assert time.time() < deadline
        report = evaluate(w, val, size, seed, params)
        report.update(seconds=elapsed, sha256=sha(path), replayed_bytes=105960372)
        print(seed, report, flush=True)
        (results / f"E022-{seed}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))

"""E020 and E021 evaluation, frozen-decoder calibration and next-token demonstration."""

import argparse
import json
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
from copy_screen import matches
from copy_screen import weights as baseline_weights
from fork import sha
from tokenizers import Tokenizer

work = Path(".runs/E020")
results = Path("results")
offset = 2.944439


def forward(w, ids, last=False):
    b, s = ids.shape
    x = w[0][ids]

    def heads(z):
        return z.reshape(b, s, -1, 64).transpose(0, 2, 1, 3)

    def rope(z):
        return mx.fast.rope(
            heads(z), 64, traditional=True, base=10000, scale=1, offset=0
        )

    for i in range(1, 49, 6):
        g, qkv, out, f, ff, down = w[i : i + 6]
        q, k, v = mx.split(mx.fast.rms_norm(x, g, 1e-5) @ qkv.T, [512, 640], axis=-1)
        z = mx.fast.scaled_dot_product_attention(
            rope(q), rope(k), heads(v), scale=0.125, mask="causal"
        )
        x = x + z.transpose(0, 2, 1, 3).reshape(b, s, 512) @ out.T
        gate, up = mx.split(mx.fast.rms_norm(x, f, 1e-5) @ ff.T, 2, axis=-1)
        x = x + (gate * mx.sigmoid(gate) * up) @ down.T
    if last:
        x = x[:, -1]
    z = mx.fast.rms_norm(x, w[-1], 1e-5)
    return (z @ w[0].T).astype(mx.float32), z.astype(mx.float32)


def load(path, step):
    state, meta = mx.load(str(path), return_metadata=True)
    assert int(meta["step"]) == step
    w = [state[str(i)].astype(mx.bfloat16) for i in range(50)]
    assert sum(a.size for a in w) == 26747392
    return w, np.array(state["50"]) if path.parent == work else None


def features(rows):
    out = subprocess.check_output([work / "train", "features"], input=rows.tobytes())
    return np.frombuffer(out, dtype="<f4").reshape(len(rows), 512, 7)


def batches(w, rows, f):
    for i in range(0, len(rows), 4):
        ids = mx.array(rows[i : i + 4].astype(np.int32))
        logits, z = forward(w, ids[:, :-1])
        true = mx.take_along_axis(logits, ids[:, 1:, None], axis=-1).squeeze(-1)
        nll = mx.logsumexp(logits, axis=-1) - true
        mx.eval(nll, z)
        yield (
            np.array(nll).astype(float),
            np.concatenate([np.array(z), f[i : i + 4, :, :5]], axis=-1),
        )


def prob(x, w):
    return 1 / (1 + np.exp(offset - x @ w))


def calibrate(w, rows):
    # Frozen decoder, one pass. Adam with constant peak rate, no weight decay.
    a = np.zeros(517)
    m = v = 0
    f = features(rows)
    for i, (loss, x) in enumerate(batches(w, rows, f)):
        if i % 4 == 0:
            grad = np.zeros(517)
        block = f[4 * i : 4 * i + 4]
        g = prob(x, a) * block[:, :, 5]
        p = np.exp(-loss)
        q = block[:, :, 6]
        delta = g * (1 - g) * (p - q) / ((1 - g) * p + g * q)
        grad += np.einsum("ijk,ij->k", x, delta) / 8192
        if i % 4 == 3:
            j = i // 4 + 1
            grad /= max(1, np.linalg.norm(grad))
            m = 0.9 * m + 0.1 * grad
            v = 0.95 * v + 0.05 * grad**2
            a -= 0.0003 * (m / (1 - 0.9**j)) / (np.sqrt(v / (1 - 0.95**j)) + 1e-8)
    return a


def demo(prompt, tok):
    w, a = load(work / "gate-3251.safetensors", 3251)
    ids = tok.encode(prompt, add_special_tokens=False).ids[-512:]
    if not ids:
        raise ValueError("Provide some text")
    logits, z = forward(w, mx.array([ids]), True)
    p = np.array(mx.softmax(logits, axis=-1))[0]
    h = ids[1 + max((i for i, t in enumerate(ids) if t >= 8189), default=-1) :]
    k, pos = matches(h)
    q = np.zeros_like(p)
    g = 0.0
    if pos:
        q = np.bincount([h[j] for j in pos], minlength=8192) / len(pos)
        x = np.r_[
            np.array(z)[0],
            1,
            k / 4,
            np.log1p(len(pos)) / 6,
            np.log1p(len(h) - pos[-1]) / 6,
            q.max(),
        ]
        g = float(prob(x, a))
    mix = p * (1 - g) + q * g
    assert np.isclose(mix.sum(), 1)
    print("Match length", k, "copy mass", g)
    for j in mix.argsort()[-5:][::-1]:
        print(repr(tok.decode([int(j)])), float(mix[j]), "decoder alone", float(p[j]))


def evaluate(tok):
    lengths = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0] * 3)
    train = np.memmap(
        work / "train.rows", dtype="<u2", mode="r", shape=(3251 * 16, 513)
    )
    rows = np.fromfile(work / "validation.rows", dtype="<u2").reshape(525, 513)
    f = features(rows)
    k = f[:, :, 1] * 4
    active = f[:, :, 5]
    q = f[:, :, 6]
    size = lengths[rows[:, 1:]]
    valid = size > 0
    assert size.sum() == 1085549
    seen = np.load(results / "E019.npz")["cache"][:, :, 2] > 0

    def bits(loss, mask=valid):
        return float(loss[valid & mask].sum() / np.log(2) / size.sum())

    def mix(loss, g):
        return -np.log((1 - g) * np.exp(-loss) + g * q)

    report = {"calibration_bytes": int(lengths[train[:512, 1:]].sum()), "steps": {}}
    checkpoints = [
        (2601, "prefix", 84773189),
        (3251, "cooldown", 105960372),
    ]
    replica = work.name == "E021"
    for step, base, nbytes in checkpoints[int(replica) :]:
        if replica:
            w = baseline_weights(43)
        else:
            path = work.parent / "E005" / (base + ".safetensors")
            assert sha(path) in (results / "E005-fork.log").read_text()
            w, _ = load(path, step)
        a = calibrate(w, train[:512])

        def score(weights, gate):
            losses = []
            gates = []
            for loss, x in batches(weights, rows, f):
                losses.append(loss)
                gates.append(prob(x, gate))
            return np.concatenate(losses), np.concatenate(gates) * active

        raw, fit = score(w, a)
        fixed = mix(raw, 0.05 * active)
        assert (
            abs(
                bits(raw)
                - (
                    1.330483010471631
                    if replica
                    else 1.3935883640676643
                    if step == 2601
                    else 1.3127059723
                )
            )
            < 1e-5
        )
        if replica:
            np.testing.assert_allclose(
                raw, np.load(results / "E019.npz")["43"], atol=1e-5
            )
        path = work / f"gate-{step}.safetensors"
        w, a = load(path, step)
        assert np.isfinite(a).all() and np.linalg.norm(a) > 0
        off, g = score(w, a)
        joint = mix(off, g)
        assert np.isfinite(joint).all()
        assert int(lengths[train[: step * 16, 1:]].sum()) == nbytes
        record = {
            "bytes": nbytes,
            "sha256": sha(path),
            "raw": bits(raw),
            "fixed": bits(fixed),
            "calibrated": bits(mix(raw, fit)),
            "disabled": bits(off),
            "joint_fixed": bits(mix(off, 0.05 * active)),
            "joint": bits(joint),
            "gate_norm": float(np.linalg.norm(a)),
            "mean_gate": {
                str(i): float(g[valid & (k == i)].mean()) for i in range(1, 5)
            },
        }
        for name, reference in [("fixed", fixed), ("raw", raw), ("disabled", off)]:
            delta = reference - joint
            record[name + "_savings"] = {
                "seen": bits(delta, seen),
                "absent": bits(delta, ~seen),
                "total": bits(delta),
                "rows_won": int(((delta * valid).sum(axis=1) > 0).sum()),
            }
        print(record, flush=True)
        report["steps"][step] = record
    (results / f"{work.name}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt")
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    if args.replicate:
        work = Path(".runs/E021")
    manifest = json.loads((work / "manifest.json").read_text())
    assert sha(work / "tokenizer.json") == manifest["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(work / "tokenizer.json"))
    if args.prompt:
        demo(args.prompt, tok)
    else:
        for name in ("train", "validation"):
            assert sha(work / (name + ".rows")) == manifest[name]["sha256"]
        evaluate(tok)

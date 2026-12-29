"""E023. Partition validation log loss using a causal history mask."""

import json
import sys
import time

import mlx.core as mx
import numpy as np
from frozen_gate import gate
from gate_eval import baseline_weights, features, forward, results, sha, work
from tokenizers import Tokenizer


def candidates(ids):
    # Copy each prefix mask before advancing to the next position.
    out = np.empty((*ids.shape, 8189), dtype=bool)
    for i, row in enumerate(ids.tolist()):
        available = np.ones(8189, dtype=bool)
        for t, x in enumerate(row):
            if x >= 8189:
                available.fill(True)
            else:
                available[x] = False
            out[i, t] = available
    return out


def score(w, params, rows, f, absent, deadline):
    chunks = []
    for i in range(0, len(rows), 4):
        assert time.time() < deadline
        block = rows[i : i + 4]
        mask = candidates(block[:, :-1])
        y = block[:, 1:]
        membership = (y < 8189) & np.take_along_axis(
            mask, np.minimum(y, 8188)[:, :, None], axis=-1
        ).squeeze(-1)
        np.testing.assert_array_equal(membership, absent[i : i + 4])
        logits, z = forward(w, mx.array(block[:, :-1].astype(np.int32)))
        true = mx.take_along_axis(
            logits, mx.array(y.astype(np.int32))[:, :, None], axis=-1
        ).squeeze(-1)
        restricted = mx.where(mx.array(mask), logits[:, :, :8189], -float("inf"))
        logz = mx.logsumexp(logits, axis=-1)
        loga = mx.logsumexp(restricted, axis=-1)
        best = mx.argmax(restricted, axis=-1)
        mx.eval(logz, loga, true, best, z)
        logz, loga, true = [np.array(t).astype(float) for t in (logz, loga, true)]
        fb = f[i : i + 4]
        x = np.concatenate([np.array(z), fb[:, :, :5]], axis=-1)
        _, g, _ = gate(params, x.reshape(-1, 517))
        g = fb[:, :, 5] / (1 + np.exp(-g.astype(float).reshape(y.shape)))
        loss = -np.log((1 - g) * np.exp(true - logz) + g * fb[:, :, 6])
        mass = logz - loga - np.log1p(-g)
        conditional = loga - true
        np.testing.assert_allclose(
            loss[membership], (mass + conditional)[membership], atol=1e-8
        )
        binary = mass.copy()
        seen = (~membership) & (y < 8189)
        binary[seen] = -np.log(-np.expm1(-mass[seen]))
        chunks.append(
            np.stack([loss, mass, conditional, np.array(best) == y, binary], axis=0)
        )
    return np.concatenate(chunks, axis=1)


def main(deadline):
    manifest = json.loads((work / "manifest.json").read_text())
    assert sha(work / "validation.rows") == manifest["validation"]["sha256"]
    assert sha(work / "tokenizer.json") == manifest["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(work / "tokenizer.json"))
    rows = np.fromfile(work / "validation.rows", dtype="<u2").reshape(525, 513)
    sizes = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0] * 3)[
        rows[:, 1:]
    ]
    valid = sizes > 0
    assert sizes.sum() == 1085549
    cache = np.load(results / "E019.npz")["cache"]
    absent = valid & (cache[:, :, 2] == 0)
    f = features(rows)
    assert not f[:, :, 6][absent].any()

    def bpb(x, mask=absent):
        return float(x[mask].sum() / np.log(2) / sizes.sum())

    def summarize(a):
        return dict(
            zip(
                ["overall", "absent", "mass", "identity", "top1", "binary"],
                [
                    bpb(a[0], valid),
                    bpb(a[0]),
                    bpb(a[1]),
                    bpb(a[2]),
                    float(a[3][absent].mean()),
                    bpb(a[4], valid),
                ],
                strict=True,
            )
        )

    report = {"absent": int(absent.sum()), "content": int(valid.sum())}
    for seed, exp in [(42, "E020"), (43, "E021")]:
        ref = json.loads((results / f"E022-{seed}.json").read_text())
        old = json.loads((results / f"{exp}.json").read_text())["steps"]["3251"]
        path = results / f"E022-{seed}.npz"
        assert sha(path) == ref["sha256"]
        p = np.load(path)
        base = score(
            baseline_weights(seed),
            [p[k] for k in ("skip", "hidden", "out")],
            rows,
            f,
            absent,
            deadline,
        )
        path = work.parent / exp / "gate-3251.safetensors"
        assert sha(path) == old["sha256"]
        state = mx.load(str(path))
        joint = score(
            [state[str(i)] for i in range(50)],
            [np.array(state["50"])],
            rows,
            f,
            absent,
            deadline,
        )
        delta = base - joint
        diff = summarize(delta)
        assert abs(bpb(base[0], valid) - ref["mlp"]["bpb"]) < 1e-5
        assert abs(bpb(joint[0], valid) - old["joint"]) < 1e-5
        assert (
            abs(
                diff["absent"]
                - (old["fixed_savings"]["absent"] - ref["mlp"]["absent_saved"])
            )
            < 1e-5
        )
        assert abs(diff["identity"] + diff["mass"] - diff["absent"]) < 1e-8
        rec = {
            "frozen": summarize(base),
            "joint": summarize(joint),
            "savings": diff,
            "mass_share": diff["mass"] / diff["absent"],
        }
        for key, j in [("identity", 2), ("mass", 1)]:
            blocks = np.where(absent, delta[j], 0).reshape(21, -1).sum(1)
            omit = (
                (blocks.sum() - blocks)
                / (sizes.sum() - sizes.reshape(21, -1).sum(1))
                / np.log(2)
            )
            rec[key + "_range"] = [float(omit.min()), float(omit.max())]
        report[seed] = rec
        print(seed, rec, flush=True)
    (results / "E023.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))

"""EXPLORATORY ANALYSIS. Checks from researchbook/chapters/training-passages.md.

Not a frozen forecast and not a record. CPU only, reads files, writes nothing, prints JSON.

    PYTHONDONTWRITEBYTECODE=1 python experiments/schedule/passage_checks.py X Y [--skip-train]

X and Y are (525, 512) per-target raw validation losses in nats, indexed like E019:
entry [i, t] scores validation row i target rows[i, t+1]. Each argument is either an
.npy path or "file.npz:key" (e.g. results/E019.npz:43 for the original seed-43 model A).
The intended final call is X = results/E025-C.npy, Y = results/E025-D.npy.
All differences are X - Y. Run from the sample-efficiency root.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
os.nice(19)

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

ROOT = Path(".runs/E005")
RESULTS = Path("results")
SEED = 20261228
BOOT = 2000
BYTES = 1085549
NAMES = ["special", "layout", "wikiat", "punct", "number", "function",
         "cap_initial", "cap_mid", "low_word", "cont_cap", "cont_low"]
CODE = {n: i for i, n in enumerate(NAMES)}
NAME_LIKE = [CODE["cap_mid"], CODE["cont_cap"]]
GRAMMAR = [CODE["layout"], CODE["wikiat"], CODE["punct"], CODE["function"]]
FUNC = set(
    "the of and in to a was is for on as with by that from at his an he it were which had be "
    "are this but her not their its or has also after first one two been they who into have would "
    "she there when him than up over during other only them all new most out more three later some "
    "while before can could about between where these against both under many until including "
    "through because such then however no if being so may each did since".split()
)
SENT = {" .", " \n", " ?", " !", " =", " ;", " :"}

# Expected training counts, first 52,016 rows (chapter tables).
EXPECT_TRAIN = {
    "positions": 26632192, "eligible": 4006445, "q1": 2476325, "partial": 1530120,
    "inactive": 13836869, "active_q0": 8788878, "seen": 12826677, "absent": 13805505,
    "special_targets": 10, "first_window_rows": 6063, "rows_with_eos": 10,
    "eligible_by_k": [2184312, 882732, 443525, 495876],
    "class_counts": {"layout": 491037, "wikiat": 233106, "punct": 2716390, "number": 757758,
                     "function": 6378790, "cap_initial": 771132, "cap_mid": 2561346,
                     "low_word": 6496710, "cont_cap": 2938388, "cont_low": 3287525},
}
EXPECT_VAL = {"valid": 268800, "seen": 129290, "absent": 139510, "q1": 24676, "partial": 15712,
              "seen_q0": 88902, "q1_name_like": 12295, "q1_grammar": 5713,
              "absent_early": 81611, "absent_late": 57899,
              "seen_q0_early": 37871, "seen_q0_late": 51031}


def feats(x):
    """Port of gate.cpp features() / E019 matches(). x: 513 ints. Per t predicting x[t+1]."""
    k = np.zeros(512, np.int8)
    q = np.zeros(512)
    seen = np.zeros(512, bool)
    start, occ, vis = 0, {}, set()
    for t in range(512):
        a = x[t]
        if a >= 8189:
            start, occ, vis = t + 1, {}, set()
            continue
        best, pos = 0, []
        for i in occ.get(a, ()):
            j, kk = i + 1, 1
            while kk < 4 and j - kk > start and x[j - 1 - kk] == x[t - kk]:
                kk += 1
            if kk > best:
                best, pos = kk, [j]
            elif kk == best:
                pos.append(j)
        occ.setdefault(a, []).append(t)
        vis.add(a)
        y = x[t + 1]
        seen[t] = y in vis
        if pos:
            k[t] = best
            q[t] = sum(1 for j in pos if x[j] == y) / len(pos)
    return k, q, seen


class Classes:
    def __init__(self, tok):
        s = [tok.decode([i]) if i < 8189 else "" for i in range(8192)]
        self.base = np.full(8192, -1)
        self.cont = np.zeros(8192, bool)
        self.cap = np.zeros(8192, bool)
        for i, w in enumerate(s):
            if i >= 8189:
                self.base[i] = CODE["special"]
            elif w in (" \n", " =") or w.strip() == "=":
                self.base[i] = CODE["layout"]
            elif "@" in w:
                self.base[i] = CODE["wikiat"]
            elif not any(c.isalnum() for c in w):
                self.base[i] = CODE["punct"]
            elif any(c.isdigit() for c in w):
                self.base[i] = CODE["number"]
            elif not w.startswith(" "):
                self.cont[i] = True
            elif w[1:2].isupper():
                self.cap[i] = True
            elif w[1:].lower() in FUNC:
                self.base[i] = CODE["function"]
            else:
                self.base[i] = CODE["low_word"]
        self.space = np.array([w.startswith(" ") or i >= 8189 for i, w in enumerate(s)])
        self.capstart = np.array([w.startswith(" ") and w[1:2].isupper() for w in s])
        self.sentend = np.array([w in SENT or i >= 8189 for i, w in enumerate(s)])

    def __call__(self, x):
        x = np.asarray(x, dtype=np.int64)
        y, prev = x[1:], x[:-1]
        c = self.base[y].copy()
        m = self.cap[y]
        c[m] = np.where(self.sentend[prev[m]], CODE["cap_initial"], CODE["cap_mid"])
        idx = np.arange(len(x))
        ws = np.maximum.accumulate(np.where(self.space[x], idx, 0))
        m = self.cont[y]
        c[m] = np.where(self.capstart[x[ws[1:][m]]], CODE["cont_cap"], CODE["cont_low"])
        assert (c >= 0).all()
        return c


def run(rows, cls):
    K = np.zeros((len(rows), 512), np.int8)
    Q = np.zeros((len(rows), 512))
    S = np.zeros((len(rows), 512), bool)
    C = np.zeros((len(rows), 512), np.int8)
    for i, r in enumerate(rows):
        K[i], Q[i], S[i] = feats(r.astype(int).tolist())
        C[i] = cls(r)
    return K, Q, S, C


def load(spec):
    if ":" in spec and spec.split(":")[0].endswith(".npz"):
        path, key = spec.rsplit(":", 1)
        a = np.load(path)[key]
    else:
        a = np.load(spec)
    a = np.asarray(a, dtype=float)
    assert a.shape == (525, 512), (spec, a.shape)
    return a


def check_train(cls):
    tr = np.array(np.memmap(ROOT / "train.rows", dtype="<u2", mode="r", shape=(3251 * 16, 513)))
    K, Q, S, C = run(tr, cls)
    y = tr[:, 1:]
    valid = y < 8189
    e = Q > 0
    got = {
        "positions": int(Q.size), "eligible": int(e.sum()), "q1": int((Q == 1).sum()),
        "partial": int((e & (Q < 1)).sum()), "inactive": int((K == 0).sum()),
        "active_q0": int(((K > 0) & ~e).sum()), "seen": int(S.sum()),
        "absent": int((valid & ~S).sum()), "special_targets": int((~valid).sum()),
        "first_window_rows": int((tr[:, 0] == 8189).sum()),
        "rows_with_eos": int((tr == 8190).any(1).sum()),
        "eligible_by_k": [int((e & (K == k)).sum()) for k in range(1, 5)],
        "class_counts": {n: int((valid & (C == i)).sum()) for i, n in enumerate(NAMES) if n != "special"},
    }
    e024 = json.loads((RESULTS / "E024.json").read_text())["copyable"]
    return {
        "counts": got,
        "match_chapter": got == EXPECT_TRAIN,
        "eligible_fraction": float(e.mean()),
        "equals_E024_copyable": float(e.mean()) == e024,
        "eligible_rate_by_64_position_bucket": [round(float(e[:, b:b + 64].mean()), 4) for b in range(0, 512, 64)],
        "late_half_share_of_eligible": round(float(e[:, 256:].sum() / e.sum()), 4),
        "eligible_rate_prefix_vs_cooldown": [round(float(e[:2601 * 16].mean()), 6), round(float(e[2601 * 16:].mean()), 6)],
    }


def boot_means(diff, masks, rng):
    """Pooled per-target means over masks, with row bootstrap draws (shared resamples)."""
    sums = np.stack([np.where(m, diff, 0).sum(1) for m in masks])
    cnts = np.stack([m.sum(1) for m in masks]).astype(float)
    idx = rng.integers(0, 525, size=(BOOT, 525))
    point = sums.sum(1) / cnts.sum(1)
    draws = sums[:, idx].sum(2) / cnts[:, idx].sum(2)
    return point, draws


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("x")
    ap.add_argument("y")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    cls = Classes(tok)
    out = {"label": "EXPLORATORY ANALYSIS, chapters/training-passages.md checks; not a frozen forecast",
           "x": args.x, "y": args.y, "difference": "x - y, nats per target"}

    rows = np.fromfile(ROOT / "validation.rows", dtype="<u2").reshape(525, 513)
    K, Q, S, C = run(rows, cls)
    z = np.load(RESULTS / "E019.npz")
    cache, sizes = z["cache"], z["sizes"]
    valid = rows[:, 1:] < 8189
    late = np.broadcast_to(np.arange(512) >= 256, valid.shape)
    masks = {
        "q1": valid & (Q == 1), "partial": valid & (Q > 0) & (Q < 1),
        "seen_q0": valid & S & (Q == 0), "absent": valid & ~S,
    }
    nl = np.isin(C, NAME_LIKE)
    gr = np.isin(C, GRAMMAR)
    val = {
        "valid": int(valid.sum()), "seen": int((valid & S).sum()), "absent": int(masks["absent"].sum()),
        "q1": int(masks["q1"].sum()), "partial": int(masks["partial"].sum()), "seen_q0": int(masks["seen_q0"].sum()),
        "q1_name_like": int((masks["q1"] & nl).sum()), "q1_grammar": int((masks["q1"] & gr).sum()),
        "absent_early": int((masks["absent"] & ~late).sum()), "absent_late": int((masks["absent"] & late).sum()),
        "seen_q0_early": int((masks["seen_q0"] & ~late).sum()), "seen_q0_late": int((masks["seen_q0"] & late).sum()),
    }
    out["validation_reconstruction"] = {
        "k_equals_E019": bool(np.array_equal(K, cache[:, :, 1].astype(np.int8))),
        "q_equals_E019": bool(np.array_equal(Q, cache[:, :, 4])),
        "seen_equals_E019": bool(np.array_equal(S, cache[:, :, 2] > 0)),
        "content_bytes": int(sizes[valid].sum()), "content_bytes_ok": int(sizes[valid].sum()) == BYTES,
        "counts": val, "match_chapter": val == EXPECT_VAL,
    }
    if not args.skip_train:
        out["training_segmentation"] = check_train(cls)

    x, y = load(args.x), load(args.y)
    assert np.isfinite(x[valid]).all() and np.isfinite(y[valid]).all()
    d = x - y
    out["overall_bpb"] = {"x": float(x[valid].sum() / np.log(2) / BYTES),
                          "y": float(y[valid].sum() / np.log(2) / BYTES)}
    out["by_copy_state"] = {
        n: {"targets": int(m.sum()), "mean_x_minus_y": float(d[m].mean()),
            "contribution_bpb": float(d[m].sum() / np.log(2) / BYTES)}
        for n, m in masks.items()
    }

    rng = np.random.default_rng(SEED)
    # H-learnability: q = 1, name-like minus grammar mean of (x - y). Threshold 0.10 nats.
    (pn, pg), draws = boot_means(d, [masks["q1"] & nl, masks["q1"] & gr], rng)
    gap = pn - pg
    gd = draws[0] - draws[1]
    lo, hi = ci(gd)
    out["H_learnability"] = {
        "targets": {"name_like": val["q1_name_like"], "grammar": val["q1_grammar"]},
        "mean_name_like": float(pn), "mean_grammar": float(pg),
        "difference": float(gap), "ci95": [lo, hi],
        "verdict": "supported" if gap > 0.10 and lo > 0 else
                   "falsified" if lo <= 0 else "inconclusive (CI > 0 but difference <= 0.10)",
    }
    # H-position: within absent and seen q=0, (late - early) of mean (x - y). Threshold 0.05 nats.
    hp = {}
    for n in ("absent", "seen_q0"):
        m = masks[n]
        (pl, pe), draws = boot_means(d, [m & late, m & ~late], rng)
        diff = pl - pe
        lo, hi = ci(draws[0] - draws[1])
        hp[n] = {"targets_early": int((m & ~late).sum()), "targets_late": int((m & late).sum()),
                 "mean_early": float(pe), "mean_late": float(pl),
                 "late_minus_early": float(diff), "ci95": [lo, hi],
                 "verdict": "consistent with selectivity" if abs(diff) < 0.05 else
                            "position entangled" if (lo > 0 or hi < 0) else "inconclusive"}
    hp["overall"] = ("falsified for selectivity" if any(v["verdict"] == "position entangled" for v in hp.values())
                     else "consistent with selectivity" if all(v["verdict"] == "consistent with selectivity" for v in hp.values())
                     else "inconclusive")
    out["H_position"] = hp

    # Decoded examples: two seeded draws per category, row-major argwhere order.
    ex = {}
    erng = np.random.default_rng(SEED)
    cats = {"q1_name_like": masks["q1"] & nl, "q1_grammar": masks["q1"] & gr,
            "absent_early": masks["absent"] & ~late, "absent_late": masks["absent"] & late,
            "seen_q0_late": masks["seen_q0"] & late}
    for n, m in cats.items():
        idx = np.argwhere(m)
        ex[n] = []
        for r, t in idx[erng.choice(len(idx), 2, replace=False)]:
            a = max(0, t - 11)
            ex[n].append({"row": int(r), "t": int(t), "context": tok.decode(rows[r, a:t + 1].tolist()),
                          "target": tok.decode([int(rows[r, t + 1])]), "k": int(K[r, t]), "q": float(Q[r, t]),
                          "class": NAMES[C[r, t]], "x": float(x[r, t]), "y": float(y[r, t])})
    out["examples"] = ex
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

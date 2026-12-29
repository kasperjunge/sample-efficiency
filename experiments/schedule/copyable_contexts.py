"""Exploratory qualitative diagnostic. Within copyable labels, does a C/R/K gap
track correct suffix vote strength or frozen baseline confidence?

This is not a test of E027 and carries no forecast. Design, groups, examples
and falsifiers are documented in researchbook/chapters/copyable-contexts.md.
Groups and examples were fixed from the E019 cache and A43 losses alone,
before any E027 output was opened. CPU only. No training, inference, GPU,
network, test data or fitting. It writes nothing and prints compact JSON on
stdout. Run it from the sample-efficiency root:

  PYTHONDONTWRITEBYTECODE=1 nice -n 19 \
    ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python -B -I \
    experiments/schedule/copyable_contexts.py [C.npy R.npy K.npy] \
    [--c-ref results/E025-C.npy] [--labels C R K]

C, R, K are (525, 512) arrays of per-token raw NLL in nats. Entry [i, t]
scores rows[i, t+1]. C is the E027 rerun of targeted C, R the shuffle among
seen labels, K the shuffle among copyable labels. --c-ref (default E025 C)
gives a within-seed numerical floor through C - Cref. With no paths the
script runs a self-test on pre-existing assets only: C = E025 C, R = E025 D
(stand-in for a shuffled arm), K = A43 (stand-in for an unweighted arm),
Cref = E025 C. It always checks group sizes, example identities, plain BPB
of A43 and an X - X zero contrast.

Inputs (read-only):
  .runs/E005/validation.rows  525 x 513 uint16
  .runs/E005/tokenizer.json   byte-level BPE. Ids >= 8189 are special.
  results/E019.npz            cache[..., 0] n, 1 k, 2 recency r, 4 q.
                              "43" = A43 raw NLL (E011 seed 43 cooldown).

Definitions (all positions are validation positions, never trained):
  valid      target < 8189, byte size > 0, n > 0
  copyable   valid & r > 0 & q > 0   (q = share of suffix-match successors
             equal to the true target; positive q implies r > 0)
  strength   strong q == 1, mid 0.5 < q < 1, weak 0 < q <= 0.5
  confidence by A43 nats: conf <= 0.3 (p >= 0.74), midc, unc >= 1.8
             (p <= 0.165). Cut points are rounded A43 tertiles over copyable
             positions (0.290, 1.782).
  delta      per position X - Y in nats, averaged over a cell's positions.
             95% CI from 2000 row bootstrap resamples, default_rng(2703).
             Each cell also reports the median and the shares of positions
             with delta < 0 and > 0, because cell means are tail-dominated.
  contrasts  conf_effect_strong = d[strong,unc] - d[strong,conf]
             conf_effect_weak   = d[weak,unc]   - d[weak,conf]
             strength_effect_unc  = d[strong,unc]  - d[weak,unc]
             strength_effect_conf = d[strong,conf] - d[weak,conf]
             interaction = conf_effect_strong - conf_effect_weak
  proxy      z = log q + A43 nats. Monotone in the C weight deficit
             1 - p/(p + g q/(1-g)) for any fixed g, using frozen A43 p as p.
             Quintiles of z over copyable positions.
Negative X - C means X has lower loss than C there.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

root = Path(".runs/E005")
CONF_CUT, UNC_CUT = 0.3, 1.8
STRENGTH = ["strong", "mid", "weak"]
CONF = ["conf", "midc", "unc"]
# Cell sizes: positions, rows (fixed from E019 cache and A43 before E027).
EXPECT = {
    ("strong", "conf"): (11667, 525), ("strong", "midc"): (6914, 525),
    ("strong", "unc"): (6095, 522), ("mid", "conf"): (715, 318),
    ("mid", "midc"): (809, 313), ("mid", "unc"): (387, 208),
    ("weak", "conf"): (1217, 466), ("weak", "midc"): (5717, 525),
    ("weak", "unc"): (6867, 525),
}
EXPECT_TOTALS = {"valid": 268740, "seen": 129290, "copyable": 40388}
# Examples: four per corner cell, drawn by default_rng(2702). For each corner
# in this order the generator permutes the cell's positions (row-major
# nonzero order) and keeps the first four with distinct rows.
# [row, t], target, k, q (3 dp), A43 nats (3 dp)
PANEL = {
    "strong_unc": [((44, 129), "aun", 2, 1.0, 6.574),
                   ((321, 17), " New", 4, 1.0, 4.532),
                   ((253, 253), " 1", 2, 1.0, 1.992),
                   ((469, 390), " three", 1, 1.0, 5.18)],
    "strong_conf": [((78, 171), ".", 1, 1.0, 0.006),
                    ((14, 433), "ify", 2, 1.0, 0.172),
                    ((45, 508), "ech", 3, 1.0, 0.004),
                    ((330, 335), "ill", 1, 1.0, 0.001)],
    "weak_unc": [((324, 496), " Japanese", 2, 0.5, 2.924),
                 ((452, 102), " east", 1, 0.143, 6.043),
                 ((355, 153), " a", 1, 0.5, 4.174),
                 ((493, 509), " However", 1, 0.071, 4.944)],
    "weak_conf": [((66, 260), " the", 1, 0.5, 0.246),
                  ((10, 335), " \n", 2, 0.286, 0.0),
                  ((138, 260), " ,", 2, 0.5, 0.204),
                  ((223, 89), " =", 2, 0.5, 0.001)],
}
A43_BPB = 1.330483
SELF_BPB = {"E025-C": 1.354206, "E025-D": 1.332672}


def load(path):
    a = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float64)
    assert a.shape == (525, 512) and np.isfinite(a).all(), path
    return a


def bpb(a, size):
    return float(a[size > 0].sum() / np.log(2) / size.sum())


def r5(x):
    return round(float(x), 5)


class Cells:
    def __init__(self, masks, boot):
        self.masks, self.boot = masks, boot
        self.idx = {k: np.nonzero(m) for k, m in masks.items()}
        self.cnt = {k: np.bincount(i, minlength=525).astype(float)
                    for k, (i, _) in self.idx.items()}

    def stats(self, d):
        point, bs, robust = {}, {}, {}
        for key, (i, t) in self.idx.items():
            v = d[i, t]
            s = np.bincount(i, v, minlength=525)
            point[key] = s.sum() / max(self.cnt[key].sum(), 1)
            bs[key] = (self.boot @ s) / np.maximum(self.boot @ self.cnt[key], 1)
            robust[key] = (float(np.median(v)), float((v < 0).mean()),
                           float((v > 0).mean()))
        return point, bs, robust


def ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [r5(lo), r5(hi)]


def summarize(cells, d):
    point, bs, robust = cells.stats(d)
    out = {"cells": {}, "contrasts": {}, "context": {}, "proxy_quintiles": []}
    for s in STRENGTH:
        for c in CONF:
            med, neg, pos = robust[(s, c)]
            out["cells"][f"{s}_{c}"] = {"mean": r5(point[(s, c)]),
                                        "ci95": ci(bs[(s, c)]),
                                        "median": r5(med),
                                        "share_neg": round(neg, 4),
                                        "share_pos": round(pos, 4)}

    def con(a, b):
        return point[a] - point[b], bs[a] - bs[b]

    defs = {
        "conf_effect_strong": (("strong", "unc"), ("strong", "conf")),
        "conf_effect_weak": (("weak", "unc"), ("weak", "conf")),
        "strength_effect_unc": (("strong", "unc"), ("weak", "unc")),
        "strength_effect_conf": (("strong", "conf"), ("weak", "conf")),
    }
    vals = {}
    for name, (a, b) in defs.items():
        vals[name] = con(a, b)
    vals["interaction"] = (vals["conf_effect_strong"][0] - vals["conf_effect_weak"][0],
                           vals["conf_effect_strong"][1] - vals["conf_effect_weak"][1])
    for name, (p, b) in vals.items():
        out["contrasts"][name] = {"value": r5(p), "ci95": ci(b),
                                  "_boot": b}
    for name in ("all_copyable", "seen_noncopyable", "absent"):
        out["context"][name] = {"mean": r5(point[name]), "ci95": ci(bs[name])}
    for j in range(5):
        key = ("z", j)
        out["proxy_quintiles"].append({"q": j + 1, "mean": r5(point[key]),
                                       "ci95": ci(bs[key])})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="*", type=Path)
    p.add_argument("--c-ref", type=Path, default=Path("results/E025-C.npy"))
    p.add_argument("--labels", nargs=3, default=None)
    args = p.parse_args()
    assert len(args.paths) in (0, 3), "give C, R and K, or nothing"

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    dec = {i: tok.decode([i]) for i in range(8189)}
    rows = np.fromfile(root / "validation.rows", dtype="<u2").reshape(525, 513)
    rows = rows.astype(np.int64)
    z = np.load("results/E019.npz")
    c, size = z["cache"], z["sizes"]
    A = np.asarray(z["43"], dtype=np.float64)
    y = rows[:, 1:]
    n, k, r, q = c[..., 0], c[..., 1], c[..., 2], c[..., 4]
    valid = (y < 8189) & (size > 0) & (n > 0)
    seen = valid & (r > 0)
    cop = seen & (q > 0)

    checks = {}
    assert abs(bpb(A, size) - A43_BPB) < 5e-7
    assert not (valid & (q > 0) & ~seen).any()
    got = {"valid": int(valid.sum()), "seen": int(seen.sum()),
           "copyable": int(cop.sum())}
    assert got == EXPECT_TOTALS, got
    smask = {"strong": cop & (q == 1), "mid": cop & (q > 0.5) & (q < 1),
             "weak": cop & (q <= 0.5)}
    cmask = {"conf": A <= CONF_CUT, "midc": (A > CONF_CUT) & (A < UNC_CUT),
             "unc": A >= UNC_CUT}
    masks = {}
    for s in STRENGTH:
        for cc in CONF:
            m = smask[s] & cmask[cc]
            masks[(s, cc)] = m
            sz = (int(m.sum()), len(set(np.nonzero(m)[0].tolist())))
            assert sz == EXPECT[(s, cc)], (s, cc, sz)
    checks["cells"] = "ok"
    masks["all_copyable"] = cop
    masks["seen_noncopyable"] = seen & (q == 0)
    masks["absent"] = valid & (r == 0)
    zz = np.where(cop, np.log(np.where(q > 0, q, 1)) + A, np.nan)
    edges = np.quantile(zz[cop], [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(zz, edges)
    for j in range(5):
        masks[("z", j)] = cop & (bins == j)
    checks["proxy_edges"] = [round(float(e), 4) for e in edges]

    # Reproduce the example draw and identities.
    rng = np.random.default_rng(2702)
    corners = {"strong_unc": ("strong", "unc"), "strong_conf": ("strong", "conf"),
               "weak_unc": ("weak", "unc"), "weak_conf": ("weak", "conf")}
    for name, key in corners.items():
        I, T = np.nonzero(masks[key])
        picks, used = [], set()
        for o in rng.permutation(len(I)):
            if I[o] in used:
                continue
            used.add(I[o])
            picks.append((int(I[o]), int(T[o])))
            if len(picks) == 4:
                break
        assert picks == [e[0] for e in PANEL[name]], (name, picks)
        for (i, t), tgt, kk, qq, aa in PANEL[name]:
            assert dec[y[i, t]] == tgt and k[i, t] == kk, (i, t)
            assert round(q[i, t], 3) == qq and round(A[i, t], 3) == aa, (i, t)
    checks["panel"] = "ok"

    rngb = np.random.default_rng(2703)
    boot = rngb.multinomial(525, np.full(525, 1 / 525), 2000).astype(float)
    cells = Cells(masks, boot)
    assert all(v["mean"] == 0 for v in summarize(cells, np.zeros_like(A))["cells"].values())
    checks["x_minus_x_zero"] = "ok"

    if args.paths:
        C, R, K = (load(x) for x in args.paths)
        labels = args.labels or [x.stem for x in args.paths]
        Cref, ref_label = load(args.c_ref), args.c_ref.stem
        mode = "contrast"
    else:
        C, R = load("results/E025-C.npy"), load("results/E025-D.npy")
        K, Cref = A, C
        labels, ref_label = ["E025-C", "E025-D(R stand-in)", "A43(K stand-in)"], "E025-C"
        assert abs(bpb(C, size) - SELF_BPB["E025-C"]) < 5e-7
        assert abs(bpb(R, size) - SELF_BPB["E025-D"]) < 5e-7
        mode = "self-test"
    for name, a in zip(labels, (C, R, K)):
        if a is not C:
            assert not np.array_equal(a, C), f"{name} equals C"

    diffs = {"K_minus_C": K - C, "R_minus_C": R - C, "K_minus_R": K - R,
             "C_minus_Cref": C - Cref}
    res = {name: summarize(cells, d) for name, d in diffs.items()}

    # Descriptive flags against the within-seed floor (exploratory only).
    noise = res["C_minus_Cref"]["contrasts"]
    for name in ("K_minus_C", "R_minus_C", "K_minus_R"):
        for cname, v in res[name]["contrasts"].items():
            floor = 2 * abs(noise[cname]["value"])
            excl = v["ci95"][0] > 0 or v["ci95"][1] < 0
            v["beyond_floor"] = bool(excl and abs(v["value"]) > floor)
    for name in res:
        for v in res[name]["contrasts"].values():
            v.pop("_boot")
    rc = res["R_minus_C"]["cells"]["strong_unc"]["mean"]
    kc = res["K_minus_C"]["cells"]["strong_unc"]["mean"]
    share = round(kc / rc, 4) if rc < 0 else None

    def cell_a(m):
        return round(float(A[m].mean()), 4)

    panel = []
    for corner, items in PANEL.items():
        for (i, t), tgt, kk, qq, aa in items:
            panel.append({
                "corner": corner, "item": [i, t], "target": tgt, "k": kk,
                "q": qq, "A43": aa, "C": round(float(C[i, t]), 3),
                "R": round(float(R[i, t]), 3), "K": round(float(K[i, t]), 3),
                "Cref": round(float(Cref[i, t]), 3),
                "K_minus_C": round(float(K[i, t] - C[i, t]), 3),
                "R_minus_C": round(float(R[i, t] - C[i, t]), 3),
            })
    panel_mean = {}
    for corner in PANEL:
        e = [x for x in panel if x["corner"] == corner]
        panel_mean[corner] = {
            "K_minus_C": round(float(np.mean([x["K_minus_C"] for x in e])), 3),
            "R_minus_C": round(float(np.mean([x["R_minus_C"] for x in e])), 3),
        }

    out = {
        "analysis": "exploratory, copyable-label contexts; not an E027 test",
        "mode": mode, "C": labels[0], "R": labels[1], "K": labels[2],
        "Cref": ref_label, "units": "nats per position; negative X-C favors X",
        "checks": checks,
        "plain_bpb": {labels[0]: r5(bpb(C, size)), labels[1]: r5(bpb(R, size)),
                      labels[2]: r5(bpb(K, size)), "A43": r5(bpb(A, size))},
        "cell_A43_mean": {f"{s}_{cc}": cell_a(masks[(s, cc)])
                          for s in STRENGTH for cc in CONF},
        "results": res,
        "K_share_of_R_strong_unc": share,
        "panel": panel, "panel_corner_means": panel_mean,
    }
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()

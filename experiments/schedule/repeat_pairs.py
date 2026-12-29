"""Exploratory analysis. Within-row matched contrast: same token, supported versus unsupported repeat.

Retrospective and descriptive, with no forecast attached. This script is not
a test of E026. Method, panel and mask sizes are documented in
researchbook/chapters/repeat-examples.md. It runs on CPU only, with no
training, inference, GPU, network, test data or fitting on validation. It
writes nothing. Compact JSON goes to stdout. Run it from the sample-efficiency
root:

  PYTHONDONTWRITEBYTECODE=1 nice -n 19 \
    ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python -I \
    experiments/schedule/repeat_pairs.py [X.npy Y.npy] [--labels X Y]

X and Y are optional (525, 512) arrays of per-token raw NLL in nats, where
entry [i, t] scores rows[i, t+1]. The contrast is delta = X - Y. With no
paths it runs a self-test, using E019 "42" (A42) as X and E019 "43" (A43)
as Y. Either way it checks the mask sizes and panel values from the chapter
and checks that an X - X contrast is exactly zero.

Inputs (read-only):
  .runs/E005/validation.rows  525 x 513 uint16
  .runs/E005/tokenizer.json   byte-level BPE. Ids >= 8189 are special tokens.
  results/E019.npz            cache[..., 0] n, 1 k, 2 recency r, 4 q.
                              "42" = A42 raw NLL, the reference A for seed 42.

Definitions:
  valid      target < 8189, byte size > 0, n > 0
  seen       valid and r > 0 (target occurs since the last special token)
  strict     S = seen & q == 1 & k >= 2;  U = seen & k == 0
  broad      S = seen & q > 0;            U = seen & q == 0
             U is also split into k == 0 and k > 0 & q == 0 ("misleading")
  group      (row, token id) with at least one S and one U position
  group DiD  mean delta over the group's S positions minus mean delta over
             its U positions. Pooled = mean over groups. 95% CI from 2000
             bootstrap resamples of rows, using default_rng(2603).
  position   sensitivity: (mean delta over all S positions in groups) minus
             (mean over all U positions in groups), the unpaired weighting
  class      training-passages appendix rules at the group's first S
             position. grammar = function, punct, layout, wikiat.
             name = cap_mid, cont_cap. Other = number, cap_initial.
Positive DiD means X loses more than Y on supported repeats than on
unsupported repeats of the same token in the same row.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

root = Path(".runs/E005")
FUNC = set(
    "the of and in to a was is for on as with by that from at his an he it were "
    "which had be are this but her not their its or has also after first one two "
    "been they who into have would she there when him than up over during other "
    "only them all new most out more three later some while before can could "
    "about between where these against both under many until including through "
    "because such then however no if being so may each did since".split()
)
GROUP = {
    "function": "grammar", "punct": "grammar", "layout": "grammar",
    "wikiat": "grammar", "cap_mid": "name", "cont_cap": "name",
    "cont_low": "cont_low", "low_word": "low_word",
    "number": "other", "cap_initial": "other",
}
CLASSES = ["grammar", "name", "cont_low", "low_word", "other"]
# [row, t_s, t_u], target, k at s, q at s, A42 at s, A42 at u (chapter, 3 dp)
PANEL = [
    (246, 234, 245, " to", 2, 1.001, 1.583, "function"),
    (279, 182, 191, " in", 2, 0.424, 2.976, "function"),
    (430, 88, 117, " the", 3, 0.689, 2.282, "function"),
    (183, 315, 317, " ,", 4, 1.466, 1.786, "punct"),
    (271, 473, 467, ' "', 4, 1.297, 0.661, "punct"),
    (391, 375, 385, " .", 2, 1.665, 1.324, "punct"),
    (64, 223, 219, " =", 2, 0.000, 0.490, "ceiling"),
    (73, 227, 235, " Forest", 4, 2.709, 2.921, "name"),
    (267, 283, 359, " River", 4, 0.364, 1.956, "name"),
    (160, 447, 391, " Tour", 4, 3.527, 3.115, "name"),
    (364, 119, 49, "u", 4, 0.396, 3.546, "piece"),
    (237, 260, 194, "ly", 2, 1.221, 4.701, "piece"),
    (328, 392, 385, "le", 3, 0.305, 3.892, "piece"),
    (384, 431, 388, "ions", 4, 0.440, 1.022, "piece"),
    (233, 340, 399, "ation", 4, 2.715, 0.980, "piece"),
    (101, 331, 325, "back", 3, 1.513, 2.885, "piece"),
    (221, 269, 231, " fields", 4, 5.099, 5.556, "word"),
    (179, 351, 356, " forces", 2, 2.729, 3.308, "word"),
    (272, 320, 243, " interchange", 4, 0.808, 6.812, "word"),
    (273, 15, 59, " 2008", 4, 3.762, 1.736, "word"),
]
EXPECT = {  # chapter aggregate table: groups, S positions, U positions
    "strict": {"all": (3407, 6143, 12934), "grammar": (1648, 2692, 10155),
               "name": (1002, 2238, 1486), "cont_low": (426, 739, 770),
               "low_word": (254, 336, 404), "other": (77, 138, 119)},
    "broad": {"all": (9868, 23754, 44341), "grammar": (4874, 13129, 34297),
              "name": (2257, 5248, 4789), "cont_low": (859, 1878, 1534),
              "low_word": (1198, 1892, 2336), "other": (680, 1607, 1385)},
}


def load(path, ref):
    a = np.load(path, mmap_mode="r") if path else ref
    a = np.asarray(a, dtype=np.float64)
    assert a.shape == (525, 512) and np.isfinite(a).all(), path
    return a


def classify(rows, y, dec, i, t):
    s = dec[y[i, t]]
    if s == " \n" or s.strip() == "=":
        return "layout"
    if "@" in s:
        return "wikiat"
    if not any(ch.isalnum() for ch in s):
        return "punct"
    if any(ch.isdigit() for ch in s):
        return "number"
    if not s.startswith(" "):
        for j in range(t, -1, -1):
            x = rows[i, j]
            if x >= 8189:
                break
            if dec[x].startswith(" "):
                return "cont_cap" if dec[x][1:2].isupper() else "cont_low"
        return "cont_low"
    if s[1:2].isupper():
        p = rows[i, t]
        stop = (" .", " \n", " ?", " !", " =", " ;", " :")
        return "cap_initial" if p >= 8189 or dec[p] in stop else "cap_mid"
    return "function" if s.strip().lower() in FUNC else "low_word"


def groups(rows, y, dec, S, U):
    g = defaultdict(lambda: ([], []))
    for i, t in zip(*np.nonzero(S)):
        g[(int(i), int(y[i, t]))][0].append(int(t))
    for i, t in zip(*np.nonzero(U)):
        g[(int(i), int(y[i, t]))][1].append(int(t))
    out = []
    for (i, tok), (s, u) in sorted(g.items()):
        if s and u:
            cls = GROUP[classify(rows, y, dec, i, s[0])]
            out.append((i, np.array(s), np.array(u), cls))
    return out


def contrast(G, d, boot_rows):
    if not G:
        return None
    row = np.array([g[0] for g in G])
    did = np.array([d[g[0], g[1]].mean() - d[g[0], g[2]].mean() for g in G])
    s_all = np.concatenate([d[g[0], g[1]] for g in G])
    u_all = np.concatenate([d[g[0], g[2]] for g in G])
    rs = np.bincount(row, did, minlength=525)
    rn = np.bincount(row, minlength=525).astype(float)
    w = boot_rows  # (B, 525) resample counts
    bs = (w @ rs) / np.maximum(w @ rn, 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "groups": len(G), "rows": int(len(set(row.tolist()))),
        "pos_s": int(s_all.size), "pos_u": int(u_all.size),
        "did": round(float(did.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "share_did_pos": round(float((did > 0).mean()), 4),
        "delta_s": round(float(np.mean([d[g[0], g[1]].mean() for g in G])), 5),
        "delta_u": round(float(np.mean([d[g[0], g[2]].mean() for g in G])), 5),
        "position_weighted_did": round(float(s_all.mean() - u_all.mean()), 5),
    }


def shifts(G, x, y_, a):
    def m(arr, k):
        return round(float(np.mean([arr[g[0], g[k]].mean() for g in G])), 4)
    return {"x_minus_A_s": m(x - a, 1), "x_minus_A_u": m(x - a, 2),
            "y_minus_A_s": m(y_ - a, 1), "y_minus_A_u": m(y_ - a, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="*", type=Path)
    p.add_argument("--labels", nargs=2, default=None)
    args = p.parse_args()
    assert len(args.paths) in (0, 2), "give both X and Y, or neither"

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    dec = {i: tok.decode([i]) for i in range(8189)}
    rows = np.fromfile(root / "validation.rows", dtype="<u2").reshape(525, 513)
    rows = rows.astype(np.int64)
    z = np.load("results/E019.npz")
    c, A, size = z["cache"], np.asarray(z["42"]), z["sizes"]
    y = rows[:, 1:]
    n, k, r, q = c[..., 0], c[..., 1], c[..., 2], c[..., 4]
    valid = (y < 8189) & (size > 0) & (n > 0)
    seen = valid & (r > 0)

    if args.paths:
        X, Y = load(args.paths[0], None), load(args.paths[1], None)
        labels = args.labels or [args.paths[0].stem, args.paths[1].stem]
        mode = "contrast"
    else:
        X, Y = A, load(None, z["43"])
        labels = ["A42", "A43"]
        mode = "self-test"
    d = X - Y

    masks = {
        "strict": (seen & (q == 1) & (k >= 2), seen & (k == 0)),
        "broad": (seen & (q > 0), seen & (q == 0)),
        "broad_u_k0": (seen & (q > 0), seen & (k == 0)),
        "broad_u_misleading": (seen & (q > 0), seen & (k > 0) & (q == 0)),
    }
    G = {name: groups(rows, y, dec, *m) for name, m in masks.items()}

    # Self-checks against the chapter. Any failure means misaligned inputs.
    checks = {}
    for name in ("strict", "broad"):
        for cls, (ng, ns, nu) in EXPECT[name].items():
            sub = G[name] if cls == "all" else [g for g in G[name] if g[3] == cls]
            got = (len(sub), sum(len(g[1]) for g in sub), sum(len(g[2]) for g in sub))
            assert got == (ng, ns, nu), (name, cls, got)
    checks["mask_sizes"] = "ok"
    for i, ts, tu, s, kk, a_s, a_u, _ in PANEL:
        assert y[i, ts] == y[i, tu] and dec[y[i, ts]] == s, (i, ts, tu)
        assert seen[i, ts] and seen[i, tu]
        assert k[i, ts] == kk and q[i, ts] == 1 and k[i, tu] == 0
        assert round(A[i, ts], 3) == a_s and round(A[i, tu], 3) == a_u, (i, ts, tu)
    checks["panel"] = "ok"
    pairs = 0
    near = 0
    for i, s, u, _ in groups(rows, y, dec, *masks["strict"]):
        _, a, b = min((abs(int(sa) - int(ub)), int(sa), int(ub)) for sa in s for ub in u)
        if classify(rows, y, dec, i, a) != classify(rows, y, dec, i, b):
            continue
        pairs += 1
        near += int(A[i, a] >= 0.3 and abs(a - b) <= 80)
    assert (pairs, near) == (3100, 1440), (pairs, near)
    checks["selection_pairs"] = [pairs, near]
    zero = np.zeros_like(d)
    rng0 = np.random.default_rng(0).multinomial(525, np.full(525, 1 / 525), 10)
    assert contrast(G["strict"], zero, rng0)["did"] == 0.0
    checks["x_minus_x_zero"] = "ok"

    rng = np.random.default_rng(2603)
    boot = rng.multinomial(525, np.full(525, 1 / 525), 2000).astype(float)

    out = {
        "analysis": "exploratory, within-row matched repeats; not an E026 test",
        "mode": mode, "x": labels[0], "y": labels[1], "delta": "x - y (nats)",
        "checks": checks,
        "pooled": {name: contrast(g, d, boot) for name, g in G.items()},
        "by_class_strict": {
            cls: contrast([g for g in G["strict"] if g[3] == cls], d, boot)
            for cls in CLASSES
        },
        "by_class_broad": {
            cls: contrast([g for g in G["broad"] if g[3] == cls], d, boot)
            for cls in CLASSES
        },
        "shift_vs_A42_strict": {
            cls: shifts(G["strict"] if cls == "all" else
                        [g for g in G["strict"] if g[3] == cls], X, Y, A)
            for cls in ["all"] + CLASSES
        },
    }
    panel = []
    for i, ts, tu, s, _, _, _, kind in PANEL:
        ds, du = d[i, ts], d[i, tu]
        panel.append({
            "item": [i, ts, tu], "target": s, "kind": kind,
            "x_s": round(float(X[i, ts]), 3), "x_u": round(float(X[i, tu]), 3),
            "y_s": round(float(Y[i, ts]), 3), "y_u": round(float(Y[i, tu]), 3),
            "delta_s": round(float(ds), 3), "delta_u": round(float(du), 3),
            "did": round(float(ds - du), 3),
        })
    dids = np.array([e["did"] for e in panel if e["kind"] != "ceiling"])
    out["panel"] = panel
    out["panel_summary"] = {
        "items_excl_ceiling": int(dids.size),
        "mean_did": round(float(dids.mean()), 4),
        "n_did_positive": int((dids > 0).sum()),
        "ceiling_did": next(e["did"] for e in panel if e["kind"] == "ceiling"),
    }
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()

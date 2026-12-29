"""Exploratory analysis. E026 whole-word first-mention versus repeat summary for A42, C prime and optionally R.

Retrospective and descriptive, with no forecast attached. This is not a test of
E026 and has no bearing on its preregistered rho criterion. CPU only, with no
training, inference, GPU, network, test data or fitting on validation. The
script writes nothing: compact JSON goes to stdout only, and bytecode writing is
disabled before the helper import. Run it from the sample-efficiency root:

  nice -n 19 ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python -I \
    experiments/schedule/repeat_word_check.py [--with-r]

results/E026-R.npy is opened only with --with-r.

The word segmentation, fixed readout, frequency counts and BPB helpers come
unchanged from word_repeats.py. The definitions match
researchbook/chapters/copy-errors.md:

  arms       A42 = results/E019.npz "42" (seed 42 raw cooldown).
             C prime = results/E026-C.npy. R = results/E026-R.npy, optional.
             All are (525, 512) raw NLL in nats, aligned with rows[:, 1:].
  fixed      E019 5% suffix readout on cached votes where k > 0.
  word       multi-piece word, every piece scored, with no history reset
             inside the word. History starts at the row start or after a
             token >= 8189.
  cont.      teacher-forced loss summed over pieces 2..n, given the gold
             first piece. Also reported per piece (sum / (n - 1)).
  group      (row, exact piece tuple) whose first scored occurrence is new to
             the row history, with at least one later occurrence. first =
             that occurrence. later = mean over the later occurrences. Each
             group has weight 1.
  frequency  exact piece-tuple count in the first 52,016 rows of
             .runs/E005/train.rows. rare <= 9, mid 10-99, common >= 100.

Caveats: "first" means first within the row, not the article. Groups select on
labels and on position, since repeats come later in the row. One seed. A42 is
not a control for C prime or R.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import word_repeats as W

ROOT = W.ROOT
SPLITS = {"rare": (0, 9), "mid": (10, 99), "common": (100, None)}
CHECK = {  # copy-errors.md seed 42 replication, per-word sums
    ("C_prime", "raw"): (4.608, 4.591),
    ("A42", "raw"): (4.719, 1.260),
    ("C_prime", "fixed"): (4.552, 2.726),
    ("A42", "fixed"): (4.712, 0.963),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--with-r", action="store_true", help="also read results/E026-R.npy")
    args = p.parse_args()
    assert (ROOT / "researchbook").is_dir(), "run from the sample-efficiency root"

    alpha, space, _ = W.tables()
    rows = np.fromfile(ROOT / ".runs/E005/validation.rows", dtype="<u2").reshape(525, 513)
    e019 = np.load(ROOT / "results/E019.npz")
    cache, sizes = e019["cache"], e019["sizes"]
    k, q = cache[..., 1], cache[..., 4]
    raw = {"A42": e019["42"], "C_prime": np.load(ROOT / "results/E026-C.npy")}
    if args.with_r:
        raw["R"] = np.load(ROOT / "results/E026-R.npy")
    for v in raw.values():
        assert v.shape == (525, 512) and np.isfinite(v).all()
    loss = {(m, kind): (x if kind == "raw" else W.fixed(x, k, q)) for m, x in raw.items() for kind in ("raw", "fixed")}
    freq = W.train_freq(alpha, space)

    recs = []
    for i in range(525):
        rl = rows[i].tolist()
        seg, s = [0] * 513, 0
        for j, x in enumerate(rl):
            if x >= 8189:
                s = j + 1
            seg[j] = s
        seen = set()
        for w in W.words(rows[i], alpha, space):
            key = tuple(rl[j] for j in w)
            if len(w) >= 2 and w[0] >= 1 and seg[w[-1]] == seg[w[0]]:
                cont = [j - 1 for j in w[1:]]
                rec = {"i": i, "key": key, "rep": key in seen, "f": freq.get(key, 0), "n": len(w)}
                for name, x in loss.items():
                    rec[name] = float(x[i, cont].sum())
                recs.append(rec)
            if w[0] >= 1:
                seen.add(key)

    grp = collections.defaultdict(list)
    for r in recs:
        grp[(r["i"], r["key"])].append(r)
    groups = [g for g in grp.values() if len(g) > 1 and not g[0]["rep"]]

    def r4(x):
        return round(float(x), 4)

    def summarize(gg):
        out = {"groups": len(gg), "later_occurrences": sum(len(g) - 1 for g in gg)}
        for (m, kind) in loss:
            for unit, div in (("word", lambda r: 1), ("piece", lambda r: r["n"] - 1)):
                first = np.array([g[0][(m, kind)] / div(g[0]) for g in gg])
                later = np.array([np.mean([x[(m, kind)] / div(x) for x in g[1:]]) for g in gg])
                out.setdefault(m, {}).setdefault(kind, {})[unit] = {
                    "first": r4(first.mean()),
                    "later": r4(later.mean()),
                    "later_minus_first": r4((later - first).mean()),
                    "share_later_gt_first": r4(np.mean(later > first)),
                }
        return out

    result = {"all": summarize(groups)}
    for name, (lo, hi) in SPLITS.items():
        result[name] = summarize([g for g in groups if g[0]["f"] >= lo and (hi is None or g[0]["f"] <= hi)])

    checks = {f"{m}_bpb_{kind}": r4(W.bpb(x, sizes)) for (m, kind), x in loss.items()}
    e026 = json.loads((ROOT / "results/E026.json").read_text())["C"]
    assert abs(checks["C_prime_bpb_raw"] - e026["overall"]) < 1e-4
    assert abs(checks["C_prime_bpb_fixed"] - e026["fixed"]) < 1e-4
    assert abs(checks["A42_bpb_raw"] - 1.3127059722872747) < 1e-4
    assert abs(checks["A42_bpb_fixed"] - 1.2957781153848777) < 1e-4
    assert len(recs) == 36580 and len(groups) == 4366
    assert sum(result[s]["groups"] for s in SPLITS) == 4366
    for (m, kind), (f, later) in CHECK.items():
        got = result["all"][m][kind]["word"]
        assert abs(got["first"] - f) <= 0.0006 and abs(got["later"] - later) <= 0.0006, (m, kind, got)
    checks["copy_errors_md_seed42_values"] = "reproduced"

    print(json.dumps({
        "label": "exploratory retrospective analysis; not a forecast or test of E026",
        "inputs": {
            "E026-C.npy": W.sha(ROOT / "results/E026-C.npy"),
            "E019.npz": W.sha(ROOT / "results/E019.npz"),
            **({"E026-R.npy": W.sha(ROOT / "results/E026-R.npy")} if args.with_r else {}),
        },
        "arms": list(raw),
        "frequency_splits": {n: [lo, hi] for n, (lo, hi) in SPLITS.items()},
        "assumptions": [
            "teacher-forced continuation loss in nats over pieces 2..n given the gold first piece",
            "fixed = E019 5% suffix readout on cached votes where k>0",
            "first mention is first within the row history, not the article",
            "groups select on labels and position; descriptive only",
            "frequency = exact piece tuple in the first 52016 training rows",
        ],
        "checks": checks,
        "paired_first_vs_later": result,
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()

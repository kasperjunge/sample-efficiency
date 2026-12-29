"""Exploratory analysis. Whole-word first-mention versus repeat losses for A43, C and optionally D.

Retrospective and descriptive, with no forecast attached. This is not a test of
E025. The method and the C/A43 values it checks are documented in
researchbook/chapters/copy-errors.md. CPU only, with no training, inference, GPU,
network, test data or fitting on validation. The script writes nothing: compact
JSON goes to stdout only. Run it from the sample-efficiency root:

  PYTHONDONTWRITEBYTECODE=1 nice -n 19 \
    ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python -I \
    experiments/schedule/word_repeats.py [--with-d]

results/E025-D.npy is opened only with --with-d.

Inputs:
  .runs/E005/validation.rows    525 x 513 uint16. Target t of row i is rows[i, t+1].
  .runs/E005/tokenizer.json     byte-level BPE. Ids >= 8189 are special tokens.
  .runs/E005/train.rows         first 52,016 rows (3251 steps x 16), the E025
                                training rows. Used only for whole-word
                                frequencies.
  results/E019.npz              "43" = A43 raw NLL (nats). cache[..., 1] = suffix
                                length k, cache[..., 4] = suffix vote share q.
  results/E025-C.npy            C raw NLL (nats), shape (525, 512).
  results/E025-D.npy            D raw NLL, with --with-d only.

Definitions:
  fixed loss    E019 readout: -log(0.95 exp(-nll) + 0.05 q) where k > 0,
                otherwise the raw nll. Uses cached votes and never looks at
                the target.
  word          starts at an alphabetic token (ignoring a leading "Ġ") that
                begins with "Ġ" or follows a non-alphabetic token. It continues
                through directly following alphabetic tokens without "Ġ".
                Alphabetic tokens are ids < 8189 whose string without a leading
                "Ġ" is non-empty and passes str.isalpha().
  multi-piece   two or more pieces, start position j >= 1, and no history
                reset (token >= 8189) between the start of the row segment
                and the end of the word.
  continuation  sum of the losses on pieces 2..n (loss index = position - 1),
                given the gold first piece. All losses are teacher-forced.
  key           exact tuple of piece ids.
  categories    use history since the last reset in the row only.
                R-same       the key occurred earlier and the preceding token
                             equals the preceding token of an earlier occurrence.
                R-changed    the key occurred earlier in a different context.
                N-seenpieces new key, but every piece id is in the history.
                N-other      everything else.
                Every word with start j >= 1, of any length, counts as an
                earlier occurrence.
  group         (row, key) whose first scored multi-piece occurrence is N-*,
                with at least one later occurrence. first = that occurrence.
                later = mean over the later occurrences. Rows are independent
                windows, so a group never spans rows.
  freq bins     whole-word training frequency of the key in the 52,016 rows:
                0, 1-9, 10-99, >=100. case = first piece starts uppercase,
                which includes sentence-initial words.
  greedy proxy  every continuation piece has p > 0.5. Sufficient but not
                necessary for greedy decoding from the gold onset.

Checks assert that the C and A43 raw values reported in copy-errors.md are
reproduced, after rounding, together with the BPB in results/E025.json.
"""

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(".")
BINS = [(0, 0), (1, 9), (10, 99), (100, None)]
CHECK = {  # copy-errors.md paired table: (first C, first A, later C, later A, groups)
    "all": (4.637, 4.840, 4.628, 1.531, 4366),
    "f0_lower": (14.76, 14.12, 14.53, 9.79, 49),
    "f0_cap": (14.90, 14.99, 15.08, 4.48, 188),
    "f1-9_lower": (9.96, 10.28, 9.86, 5.81, 90),
    "f1-9_cap": (13.01, 12.74, 13.21, 3.33, 342),
    "f10-99_lower": (3.84, 4.07, 3.80, 2.17, 426),
    "f10-99_cap": (6.28, 6.79, 6.31, 1.44, 970),
    "f100+_lower": (1.10, 1.18, 1.05, 0.66, 1220),
    "f100+_cap": (2.13, 2.39, 2.07, 0.52, 1081),
}
CAT_COUNTS = {"R-same": 3041, "R-changed": 5354, "N-seenpieces": 498}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tables():
    tok = Tokenizer.from_file(str(ROOT / ".runs/E005/tokenizer.json"))
    vocab = [tok.id_to_token(i) or "" for i in range(8192)]
    alpha = np.array([v.removeprefix("Ġ").isalpha() for v in vocab])
    alpha[8189:] = False
    space = np.array([v.startswith("Ġ") for v in vocab])
    cap = np.array([v.lstrip("Ġ")[:1].isupper() for v in vocab])
    return alpha, space, cap


def words(r, alpha, space):
    a, s = alpha[r], space[r]
    out, w = [], None
    for j in range(len(r)):
        if a[j] and (s[j] or j == 0 or not a[j - 1]):
            if w:
                out.append(w)
            w = [j]
        elif a[j]:
            w.append(j)
        else:
            if w:
                out.append(w)
            w = None
    if w:
        out.append(w)
    return out


def train_freq(alpha, space):
    tr = np.fromfile(ROOT / ".runs/E005/train.rows", dtype="<u2")
    tr = tr[: 52016 * 513].reshape(52016, 513)
    freq = collections.Counter()
    for r in tr:
        rl = r.tolist()
        for w in words(r, alpha, space):
            if len(w) > 1:
                freq[tuple(rl[j] for j in w)] += 1
    return freq


def fixed(nll, k, q):
    return np.where(k > 0, -np.log(0.95 * np.exp(-nll) + 0.05 * q), nll)


def bpb(nll, sizes):
    return float(nll[sizes > 0].sum() / math.log(2) / sizes.sum())


def bin_name(f):
    for lo, hi in BINS:
        if f >= lo and (hi is None or f <= hi):
            return f"f{lo}" if lo == hi else (f"f{lo}+" if hi is None else f"f{lo}-{hi}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--with-d", action="store_true", help="also read results/E025-D.npy")
    args = p.parse_args()
    assert (ROOT / "researchbook").is_dir(), "run from the sample-efficiency root"

    alpha, space, cap = tables()
    rows = np.fromfile(ROOT / ".runs/E005/validation.rows", dtype="<u2").reshape(525, 513)
    e019 = np.load(ROOT / "results/E019.npz")
    cache, sizes = e019["cache"], e019["sizes"]
    k, q = cache[..., 1], cache[..., 4]
    raw = {"A43": e019["43"], "C": np.load(ROOT / "results/E025-C.npy")}
    if args.with_d:
        raw["D"] = np.load(ROOT / "results/E025-D.npy")
    for v in raw.values():
        assert v.shape == (525, 512) and np.isfinite(v).all()
    loss = {f"{m}_{kind}": (x if kind == "raw" else fixed(x, k, q)) for m, x in raw.items() for kind in ("raw", "fixed")}
    freq = train_freq(alpha, space)

    recs = []
    for i in range(525):
        rl = rows[i].tolist()
        seg, s = [0] * 513, 0
        for j, x in enumerate(rl):
            if x >= 8189:
                s = j + 1
            seg[j] = s
        seen = collections.defaultdict(list)
        for w in words(rows[i], alpha, space):
            key = tuple(rl[j] for j in w)
            st = seg[w[0]]
            prev = rl[w[0] - 1] if w[0] - 1 >= st else -1
            if len(w) >= 2 and w[0] >= 1 and seg[w[-1]] == st:
                hist = set(rl[st : w[0]])
                if key in seen:
                    cat = "R-same" if prev != -1 and prev in seen[key] else "R-changed"
                elif all(x in hist for x in key):
                    cat = "N-seenpieces"
                else:
                    cat = "N-other"
                cont = [j - 1 for j in w[1:]]
                rec = {"i": i, "key": key, "cat": cat, "cap": bool(cap[key[0]]), "f": freq.get(key, 0)}
                for name, x in loss.items():
                    rec[name] = float(x[i, cont].sum())
                    rec[name + "_greedy"] = bool((np.exp(-x[i, cont]) > 0.5).all())
                recs.append(rec)
            if w[0] >= 1:
                seen[key].append(prev)

    def r4(x):
        return round(float(x), 4)

    cats = {}
    for c in ("R-same", "R-changed", "N-seenpieces", "N-other"):
        rr = [r for r in recs if r["cat"] == c]
        cats[c] = {"words": len(rr), **{n: r4(np.mean([r[n] for r in rr])) for n in loss}, **{n + "_greedy": r4(np.mean([r[n + "_greedy"] for r in rr])) for n in loss}}

    grp = collections.defaultdict(list)
    for r in recs:
        grp[(r["i"], r["key"])].append(r)
    groups = [g for g in grp.values() if len(g) > 1 and g[0]["cat"].startswith("N")]

    def summarize(gg):
        out = {"groups": len(gg), "later_occurrences": sum(len(g) - 1 for g in gg)}
        for n in loss:
            first = np.array([g[0][n] for g in gg])
            later = np.array([np.mean([x[n] for x in g[1:]]) for g in gg])
            out[n] = {
                "first": r4(first.mean()),
                "later": r4(later.mean()),
                "later_minus_first": r4((later - first).mean()),
                "share_later_gt_first": r4(np.mean(later > first)),
                "share_later_gt_first_plus1": r4(np.mean(later > first + 1)),
            }
        return out

    paired = {"all": summarize(groups)}
    for lo, hi in BINS:
        for cp in (False, True):
            name = f"{bin_name(lo)}_{'cap' if cp else 'lower'}"
            paired[name] = summarize([g for g in groups if bin_name(g[0]["f"]) == bin_name(lo) and g[0]["cap"] == cp])

    checks = {
        "C_bpb_raw": r4(bpb(loss["C_raw"], sizes)),
        "C_bpb_fixed": r4(bpb(loss["C_fixed"], sizes)),
        "A43_bpb_raw": r4(bpb(loss["A43_raw"], sizes)),
        "A43_bpb_fixed": r4(bpb(loss["A43_fixed"], sizes)),
    }
    summary = json.loads((ROOT / "results/E025.json").read_text())["C"]
    assert abs(checks["C_bpb_raw"] - summary["overall"]) < 1e-4
    assert abs(checks["C_bpb_fixed"] - summary["fixed"]) < 1e-4
    assert abs(checks["A43_bpb_raw"] - 1.330483) < 1e-4
    assert abs(checks["A43_bpb_fixed"] - 1.311414) < 1e-4
    assert len(recs) == 36580 and sum(len(r["key"]) - 1 for r in recs) == 58558
    for c, n in CAT_COUNTS.items():
        assert cats[c]["words"] == n, (c, cats[c]["words"])
    for name, (fc, fa, lc, la, n) in CHECK.items():
        got = paired[name]
        tol = 0.0005 if name == "all" else 0.005
        assert got["groups"] == n, (name, got["groups"])
        for v, ref in ((got["C_raw"]["first"], fc), (got["A43_raw"]["first"], fa), (got["C_raw"]["later"], lc), (got["A43_raw"]["later"], la)):
            assert abs(v - ref) <= tol + 1e-9, (name, v, ref)
    assert abs(paired["all"]["C_raw"]["share_later_gt_first"] - 0.488) <= 0.0006  # chapter rounds to 0.1 percentage point; values here are rounded to 4 places
    assert abs(paired["all"]["A43_raw"]["share_later_gt_first"] - 0.115) <= 0.0006
    checks["copy_errors_md_paired_values"] = "reproduced"

    report = {
        "label": "exploratory retrospective analysis; not a forecast or test of E025",
        "inputs": {
            "E025-C.npy": sha(ROOT / "results/E025-C.npy"),
            "E019.npz": sha(ROOT / "results/E019.npz"),
            **({"E025-D.npy": sha(ROOT / "results/E025-D.npy")} if args.with_d else {}),
        },
        "arms": list(raw),
        "assumptions": [
            "teacher-forced continuation loss in nats, given the gold first piece",
            "fixed = E019 5% suffix readout on cached votes where k>0",
            "history resets at row start and after token >= 8189",
            "case is a rough proxy for names and includes sentence-initial words",
            "categories and groups are defined from the labels, so they are descriptive only",
            "whole-word frequency counts exact piece tuples in the first 52016 training rows",
            "A43 is a separate run, not a shuffled control. One seed, shared validation.",
        ],
        "denominators": {"scored_targets": int((sizes > 0).sum()), "multi_piece_words": len(recs), "continuation_pieces": sum(len(r["key"]) - 1 for r in recs)},
        "checks": checks,
        "categories": cats,
        "paired_first_vs_later": paired,
    }
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()

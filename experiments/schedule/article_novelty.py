"""Exploratory analysis. Split locally absent validation targets by article history.

Retrospective and descriptive, with no forecast attached. The segmentation is
documented in researchbook/chapters/local-novelty.md. It uses only the 525
validation rows, the tokenizer, the validation parquet, token counts from the
training rows and results/E019.npz. It never reads test data and uses no GPU or
network. It writes nothing; the JSON report goes to stdout.

The script rebuilds each validation article exactly as bloodGPT's
trainer/prepare.py does: BOS + ids + EOS, 513-token windows with stride 512,
tails dropped, and rows shuffled with random.Random(17). It then maps every
stored row to its (article, chunk) by exact bytes. "Absent" is the E023 set: a
content target outside the row history since the row start or the last
special. Each absent target is classified as follows.

  reset-only     (CUT)  The token ID occurred earlier in the same article,
                        before this row started. It is absent only because
                        history resets at the row boundary.
  article-first  (NEW)  First occurrence of the ID in the article.

Ordered fine segments: seen, CUT-near (previous occurrence at most 512 tokens
back), CUT-far, NEW-top100 (train-frequency rank <= 100), NEW-nonword (no
letters), NEW-variant (the whole word appeared earlier, ignoring case),
NEW-fragment (non-initial piece of a new word), NEW-initial-cap and
NEW-initial-lower.

Optional inputs: one or two arrays of raw per-target NLL in nats with shape
(525, 512), aligned with validation.rows targets rows[:, 1:]. Pass each as
path.npy or path.npz:key. Each array is compared to A43 (results/E019.npz key
"43", E011 raw seed 43). Two arrays are also compared to each other. Savings are
reference minus model in BPB over all 1,085,549 content bytes. Sensitivity drops
one of the 60 articles at a time, renormalizing the byte denominator, and
reports min, max and the jackknife SE.

Run from the project root with the bloodGPT environment, which provides numpy,
pyarrow and tokenizers:

  PYTHONDONTWRITEBYTECODE=1 \\
    ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python -B \\
    experiments/schedule/article_novelty.py [MODEL [MODEL]] [--labels L1 L2]

  # Self-test of the comparison path using E019 seed 42 as a stand-in model:
  ... article_novelty.py results/E019.npz:42 --labels A42

The data directory is the resolved parent of .runs/E020/validation.rows, which
must contain validation-00000-of-00001.parquet, tokenizer.json, train.rows and
manifest.json. The script takes about a minute on CPU.
"""

import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

results = Path("results")
ROWS, WIDTH, VOCAB = 525, 513, 8189
BOS, EOS = 8189, 8190
LN2 = np.log(2)
ALNUM = rb"[A-Za-z0-9\x80-\xff]"
SEGMENTS = [
    "seen",
    "CUT-near",
    "CUT-far",
    "NEW-top100",
    "NEW-nonword",
    "NEW-variant",
    "NEW-fragment",
    "NEW-initial-cap",
    "NEW-initial-lower",
]
# Regression values from the exploratory run recorded in the chapter.
EXPECTED = {
    "seen": 129290,
    "CUT-near": 29757,
    "CUT-far": 44456,
    "NEW-top100": 5145,
    "NEW-nonword": 3104,
    "NEW-variant": 2761,
    "NEW-fragment": 16714,
    "NEW-initial-cap": 7255,
    "NEW-initial-lower": 30318,
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def articles(path):
    # Mirrors prepare.articles for one parquet file.
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4000, columns=["text"]):
        for line in batch.column(0).to_pylist():
            if line.startswith(" = ") and not line.startswith(" = = "):
                if parts:
                    yield "".join(parts)
                parts = []
            if line:
                parts.append(line)
    if parts:
        yield "".join(parts)


def byte_table(tok_path):
    vocab = json.loads(Path(tok_path).read_text())["model"]["vocab"]
    inv = {v: k for k, v in vocab.items()}
    assert set(inv) == set(range(VOCAB))
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    table = [bytes(u2b[ch] for ch in inv[i]) for i in range(VOCAB)]
    assert all(len(table[i]) == len(inv[i]) for i in range(VOCAB))
    return table


def rebuild(data, rows, manifest):
    parquet = data / "validation-00000-of-00001.parquet"
    assert sha(parquet) == manifest["inputs"][parquet.name]
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    docs, seen = [], set()
    for doc in articles(parquet):
        key = hashlib.sha256(" ".join(doc.split()).casefold().encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            docs.append(doc)
    random.Random(123).shuffle(docs)
    assert len(docs) == manifest["validation"]["articles"]
    index = {r.tobytes(): i for i, r in enumerate(rows)}
    art = np.full(ROWS, -1)
    chunk = np.full(ROWS, -1)
    streams, windows, tokens = [], [], 0
    for a, doc in enumerate(docs):
        ids = tok.encode(doc).ids
        assert tok.decode(ids) == doc
        tokens += len(ids)
        st = np.asarray([BOS] + ids + [EOS], dtype="<u2")
        streams.append(st)
        for k, j in enumerate(range(0, len(st) - 512, 512)):
            r = index[st[j : j + WIDTH].tobytes()]
            assert art[r] == -1
            art[r], chunk[r] = a, k
            windows.append((a, k))
    assert tokens == manifest["validation"]["tokens"]
    assert (art >= 0).all() and len(windows) == ROWS
    random.Random(17).shuffle(windows)
    assert all((art[i], chunk[i]) == windows[i] for i in range(ROWS))
    for r in range(ROWS):
        if chunk[r] > 0:
            prev = np.flatnonzero((art == art[r]) & (chunk == chunk[r] - 1))
            assert len(prev) == 1 and rows[prev[0], -1] == rows[r, 0]
    return art, chunk, streams


def segment(rows, art, chunk, streams, absent, valid, rank, table):
    seg = np.full((ROWS, 512), "", dtype=object)
    cache = {}
    for r in range(ROWS):
        a, k = art[r], chunk[r]
        st = streams[a]
        if a not in cache:
            ids = st[1:-1]
            offs = np.concatenate([[0], np.cumsum([len(table[i]) for i in ids])])
            cache[a] = (offs, b"".join(table[i] for i in ids))
        offs, text = cache[a]
        last = {}
        for g in range(1, 512 * k + 1):
            last[int(st[g])] = g
        for t in range(512):
            g = 512 * k + t + 1
            y = int(st[g])
            assert y == rows[r, t + 1]
            if not valid[r, t]:
                seg[r, t] = "special"
            elif not absent[r, t]:
                seg[r, t] = "seen"
            elif y in last:
                seg[r, t] = "CUT-near" if g - last[y] <= 512 else "CUT-far"
            elif rank[y] <= 100:
                seg[r, t] = "NEW-top100"
            elif not re.search(rb"[A-Za-z\x80-\xff]", table[y]):
                seg[r, t] = "NEW-nonword"
            else:
                p = offs[g - 1] + re.search(ALNUM, table[y]).start()
                w0 = p
                while w0 > 0 and re.match(ALNUM, text[w0 - 1 : w0]):
                    w0 -= 1
                w1 = p
                while w1 < len(text) and re.match(ALNUM, text[w1 : w1 + 1]):
                    w1 += 1
                word = text[w0:w1]
                pat = rb"(?<![A-Za-z0-9\x80-\xff])" + re.escape(word) + rb"(?!" + ALNUM + rb")"
                if re.search(pat, text[:w0], re.I):
                    seg[r, t] = "NEW-variant"
                elif w0 != p:
                    seg[r, t] = "NEW-fragment"
                elif word[:1].isupper():
                    seg[r, t] = "NEW-initial-cap"
                else:
                    seg[r, t] = "NEW-initial-lower"
            last[y] = g
    return seg


def load(spec):
    if ":" in spec and spec.split(":", 1)[0].endswith(".npz"):
        path, key = spec.split(":", 1)
        x = np.load(path)[key]
    else:
        x = np.load(spec)
    x = np.asarray(x, dtype=float)
    assert x.shape == (ROWS, 512), x.shape
    assert np.isfinite(x).all() and (x >= 0).all()
    return x


def contribution(x, mask, sizes, art):
    total = float(x[mask].sum() / LN2 / sizes.sum())
    loo = np.array(
        [
            x[mask & (art != a)[:, None]].sum() / LN2 / sizes[art != a].sum()
            for a in range(60)
        ]
    )
    se = float(np.sqrt(59 / 60 * ((loo - loo.mean()) ** 2).sum()))
    return dict(bpb=total, loo_min=float(loo.min()), loo_max=float(loo.max()), jackknife_se=se)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", nargs="*", help="up to two path.npy or path.npz:key")
    ap.add_argument("--labels", nargs="*")
    args = ap.parse_args()
    assert len(args.models) <= 2
    labels = args.labels or [f"model{i + 1}" for i in range(len(args.models))]
    assert len(labels) == len(args.models)

    data = Path(".runs/E020/validation.rows").resolve().parent
    manifest = json.loads((data / "manifest.json").read_text())
    assert sha(data / "validation.rows") == manifest["validation"]["sha256"]
    assert sha(data / "tokenizer.json") == manifest["tokenizer_sha256"]
    assert sha(data / "train.rows") == manifest["train"]["sha256"]
    rows = np.fromfile(data / "validation.rows", dtype="<u2").reshape(ROWS, WIDTH)
    table = byte_table(data / "tokenizer.json")

    e019 = np.load(results / "E019.npz")
    sizes, ref = e019["sizes"], {s: e019[s].astype(float) for s in ("42", "43")}
    summary = json.loads((results / "E019-summary.json").read_text())
    valid = sizes > 0
    assert sizes.sum() == 1085549 and valid.sum() == 268800
    for s in ref:
        assert abs(ref[s][valid].sum() / LN2 / sizes.sum() - summary[s]["base"]) < 1e-9

    # E023 absent definition, recomputed and checked against the E019 cache.
    absent = np.zeros((ROWS, 512), dtype=bool)
    for r in range(ROWS):
        available = np.ones(VOCAB, dtype=bool)
        for t in range(512):
            x = rows[r, t]
            if x >= VOCAB:
                available[:] = True
            else:
                available[x] = False
            y = rows[r, t + 1]
            absent[r, t] = y < VOCAB and available[y]
    assert (absent == (valid & (e019["cache"][:, :, 2] == 0))).all()
    assert absent.sum() == 139510

    art, chunk, streams = rebuild(data, rows, manifest)
    train = np.memmap(data / "train.rows", dtype="<u2", mode="r").reshape(-1, WIDTH)
    freq = np.bincount(train[:, 1:].ravel(), minlength=8192)[:VOCAB]
    rank = np.empty(VOCAB, dtype=int)
    rank[np.argsort(-freq, kind="stable")] = np.arange(1, VOCAB + 1)
    seg = segment(rows, art, chunk, streams, absent, valid, rank, table)

    masks = {s: seg == s for s in SEGMENTS}
    counts = {s: int(m.sum()) for s, m in masks.items()}
    assert counts == EXPECTED, counts
    masks = {
        "all": valid,
        "seen": masks["seen"],
        "absent": absent,
        "reset-only": masks["CUT-near"] | masks["CUT-far"],
        "article-first": absent & ~(masks["CUT-near"] | masks["CUT-far"]),
        "absent t<32": absent & (np.arange(512) < 32)[None, :],
        **{s: m for s, m in masks.items() if s != "seen"},
    }
    assert counts["seen"] + absent.sum() == valid.sum()
    assert not (valid & ~np.logical_or.reduce([seg == s for s in SEGMENTS])).any()

    report = {
        "label": "exploratory, retrospective, no forecast",
        "rows": {"article_start": int((chunk == 0).sum()), "continuation": int((chunk > 0).sum())},
        "articles": 60,
        "counts": {k: int(m.sum()) for k, m in masks.items()},
        "reference": {
            s: {k: contribution(ref[s], m, sizes, art)["bpb"] for k, m in masks.items()}
            for s in ref
        },
        "noise_A43_minus_A42": {
            k: contribution(ref["43"] - ref["42"], m, sizes, art) for k, m in masks.items()
        },
    }
    models = [load(p) for p in args.models]
    for label, spec, x in zip(labels, args.models, models, strict=True):
        report[label] = {
            "source": spec,
            "sha256": sha(spec.split(":", 1)[0]),
            "bpb": {k: contribution(x, m, sizes, art)["bpb"] for k, m in masks.items()},
            "savings_vs_A43": {
                k: contribution(ref["43"] - x, m, sizes, art) for k, m in masks.items()
            },
        }
    if len(models) == 2:
        report[f"loss_{labels[1]}_minus_{labels[0]}"] = {
            k: contribution(models[1] - models[0], m, sizes, art) for k, m in masks.items()
        }
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()

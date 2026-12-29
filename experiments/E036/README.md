# E036 · Exact token-pair reuse

See the [protocol](../../researchbook/experiments/E036.md) and [evidence](../../researchbook/evidence/EV041.md). Launch revision `f3b186eb116e35eb86cef5d837d252ceba95ab8f` requires the E005 prefix, tokenizer, training rows and the E034 and E035 local traces under `results/<ID>/run1/probes.jsonl`. Those traces identify articles to exclude.

```sh
uv run --locked python -m experiments.E036.run --directory results/E036/rerun
```

The seeded pool supplies 1200 potential probes. Each source nominates probe pairs that meet the matching criteria. The selector remembers the latest eligible source for each ordered pair. When another source favors the opposite probe it closes the group, retiring both sources and both probes. In row order A, B, X, Y, only AX and BY share adjacent letter-only token pairs. Both updates are evaluated with identical masks on each probe.

With the completed study checkout and original local E036 trace restored, run these checks.

```sh
researchbooks reproduce E036 --run
uv run --locked python -m reproductions.E036.analyze
uv run --locked python -m reproductions.E036.audit
```

The standard library verifier checks the primary mean from recorded scores. The analysis adds whole-group bootstrap intervals and a decomposition. A subset's contribution weights its per-token gain by the number of selected positions in each probe divided by 128. Only the audit needs the training rows, tokenizer and earlier traces. It reconstructs the groups and uses numeric pair IDs to check overlap and counts independently.

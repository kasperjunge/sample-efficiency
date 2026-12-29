# E034 · Transfer across intact articles

[Protocol](../../researchbook/experiments/E034.md) and [evidence](../../researchbook/evidence/EV039.md). At launch revision `b76a5565363cf9c6eca458e21b91b64fe2f56d95`, restore the train rows, tokenizer and E005 prefix locally as for E032. The runner imports the pinned E032 feature definition and E033 update. Neither requires previous result files.

```sh
uv run --locked python -m experiments.E034.run --directory results/E034/rerun
```

With the completed study checkout and local trace in `results/E034/run1/probes.jsonl`, use these checks.

```sh
researchbooks reproduce E034 --run
uv run --locked python -m reproductions.E034.analyze
uv run --locked python -m reproductions.E034.audit
```

The standard-library verifier checks the primary mean from recorded per-source scores. The analysis adds group intervals and diagnostics. The audit needs the original train rows and tokenizer to verify article groups, token overlap, masked patterns and bigrams. Row IDs are ordered A, B, X, Y. Each update stores X then Y. The aligned comparisons are AX and BY. The crossed comparisons are AY and BX.

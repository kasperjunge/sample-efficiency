# E033 · Fixed-vocabulary transfer

The [protocol](../../researchbook/experiments/E033.md) and [evidence](../../researchbook/evidence/EV038.md) describe the crossover. At launch revision `48be8b658e3d231e5baab744de0e95bad996bdb9`, use the same local training rows, tokenizer and E005 prefix as E032. Run from the repository root with a new output directory.

```sh
uv run --locked python -m experiments.E033.run --directory results/E033/rerun
```

With the completed study checkout and original local trace at `results/E033/run1/probes.jsonl`, run the following checks. Only the selection audit needs the original training rows and tokenizer.

```sh
researchbooks reproduce E033 --run
uv run --locked python -m reproductions.E033.analyze
uv run --locked python -m reproductions.E033.audit
```

The first recomputes the primary paired mean. The second calculates the group bootstrap intervals. The third reconstructs the passage choices and checks exact phrase overlap. Neither training nor analysis requires validation or test rows.

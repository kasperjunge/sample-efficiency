# E035 · Transfer without shared adjacent pairs

See the [protocol](../../researchbook/experiments/E035.md) and [evidence](../../researchbook/evidence/EV040.md). Launch revision `8cb54ebd73ee2d261c582156f4f4bcd167a947c8` uses E032's checkpoint and features, E033's update and E034's article reconstruction. Restore the E005 prefix, tokenizer and training rows. The E034 trace must be in `results/E034/run1/probes.jsonl` to exclude its articles. Only its article IDs enter selection.

```sh
uv run --locked python -m experiments.E035.run --directory results/E035/rerun
```

The first 3000 eligible passages are potential probes. For each new source, the selector excludes any probe sharing an uncommon token or an adjacent pair. It stores the most recent eligible source for each ordered probe pair. When another source favors the opposite probe and meets the same requirements, it closes the group and retires all four passages. This avoids reusing an article. The nonletter category includes punctuation, numbers, whitespace and tokens outside the ASCII letter rule.

With the completed study checkout and local E035 trace in `results/E035/run1/probes.jsonl`, run the following from the project root.

```sh
researchbooks reproduce E035 --run
uv run --locked python -m reproductions.E035.analyze
uv run --locked python -m reproductions.E035.audit
```

The independent standard library calculation checks the paired mean. The analysis adds group bootstrap intervals. The audit reconstructs the groups from training rows and E034 exclusions and independently checks overlap using numeric adjacent-pair IDs. The row order is A, B, X, Y. Each source update stores gains on X and Y in that order. Letter patterns favor AX and BY over AY and BX.

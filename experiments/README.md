# Replay trial

Run from the sample-efficiency project root on Apple Silicon. Set DATA to a directory with the original manifest.json, tokenizer.json, scores.jsonl, train.rows and validation.rows. The scripts use the prepared rows read-only. Digests are in the project manifest. Leave the test split untouched.

```sh
uv venv --python 3.12
uv pip install mlx==0.33.0 mlx-metal==0.33.0 numpy==2.5.5
mkdir -p results
.venv/bin/python experiments/reference.py "$DATA" > results/reference.json
.venv/bin/python experiments/replay.py "$DATA" --deadline "$DEADLINE" > results/E001.jsonl
.venv/bin/python experiments/branch.py "$DATA" --deadline "$DEADLINE" > results/E002.jsonl
.venv/bin/python experiments/summarize.py > results/summary.json
```

Set DEADLINE to the authorized Unix stop time in seconds, leaving time for analysis. Use a separate output directory or checkout to preserve original results. The GPU can vary numerically across runs.

## Estimand

For each seed draw 8192 rows without replacement, sort by scored byte length, pair neighbors, keep exact matches, then sample 1024 pairs. Randomly choose which side is familiar in each pair. The second pass visits shuffled pair indices in the same order in every branch. This controls content bytes per batch and target count exactly. It favors lengths with many matches. Distinct rows can still share articles, phrases and topics.

The first 512 tokens predict the next 512 within each row. AdamW uses a constant 0.002 learning rate, default betas and 0.01 weight decay. The 1,509,888-parameter model uses learned positions, two pre-norm causal blocks, four heads, GELU, 512-wide MLPs and tied input/output embeddings. Validation sums negative log likelihood over content targets only, divides by log(2) and the total scored content bytes. Familiar BPB uses the first 64 rows from the common prefix. It measures fit to familiar material, not exact recall.

All branches perform equal model work per arm. Branching avoids recomputing the shared prefix. Diagnostic evaluations and replication are research overhead. The tiny model cannot certify compute parity with the historical model.

## Follow-ups

E003 uses only counts from the E002 draws. E004 uses matched groups of four instead of pairs, 512 rows per pass and 128 updates per pass. The independent frequency bins use additional training rows for analysis only. These rows never enter the gradient updates. The byte limit in the project concerns scored training bytes. These experiments separately report their actual scored volumes.

```sh
.venv/bin/python experiments/frequency.py "$DATA" --deadline "$DEADLINE" > results/E003.json
.venv/bin/python experiments/passes.py "$DATA" --deadline "$DEADLINE" > results/E004.jsonl
.venv/bin/python experiments/trajectory.py > results/trajectory.json
```

All validation and familiar scores use the same content metric. Positive gaps mean a lower loss for fresh text. The E002 retained fraction is an average of within-seed ratios of improvements from the shared starting checkpoint. The E004 primary contrast is gap at pass four minus gap at pass two. The studies reuse a single validation split. Seeds vary initialization and the data draw jointly.

## Historical-size schedule studies

See the [schedule protocol and reproduction instructions](schedule/README.md) for E005 through E008. These use the historical native trainer and full validation scorer. Report these results separately from the tiny-model replay trials.

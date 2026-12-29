# Schedule experiment on the historical model

Use a fresh workspace for reproduction. This experiment depends on the external bloodGPT trainer, a working Blood compiler and its built MLX library, the local data verified by the reference audit, and the original Python scoring environment. See results/E005-build.json and results/E008-build.json for source and binary hashes. The trainer sources were local and uncommitted at the time of this run. A Git commit alone cannot identify them.

## Design

Seed 42, original sequence order, 16 independent 512-target rows per update, 26,747,392 parameters and one common 2601-step prefix. Every endpoint has 26,632,192 targets and 105,960,372 scored bytes. The fixed validation split contains 525 rows. No held-out test data enters this comparison.

The standard executable takes the original 15481-step horizon and a stop update. To preserve the warmup and the exact optimizer state, both alternate executables use the same horizon and a different rate function only after update 2601. All branches start from one file. The native saver replaces the working checkpoint atomically. The driver verifies prefix digests and keeps outputs under separate names. The internal checkpoint ID does not distinguish these new policies. Keep the labels and logs together. Never resume these endpoints as the original run.

At updates 2602 through 3251, the constant arm stays at 0.0003. The cooldown follows a line from 0.0003 at 2601 to 0.00003 at 3251. The mean arm drops once to the arithmetic average of the 650 actual rates. Each branch restarts at matching step boundaries to accumulate six FP32 parameter snapshots. These are evaluated separately and never used for gradients. Different launches can introduce numerical variation.

## Reproduction

Set TRAINER and DATA to absolute paths. PY points to the original scoring environment with MLX, NumPy and tokenizers. Set DEADLINE to an authorized Unix cutoff with room for evaluation and handoff. The original session used a separate subprocess timeout for the prefix. Keep the same protection on reproduction.

```sh
mkdir -p .runs/E005 results
for f in tokenizer.json manifest.json validation.rows train.rows; do
  ln -s "$DATA/$f" ".runs/E005/$f"
done
"$PY" experiments/reference.py "$DATA" > results/reference.json
"$PY" experiments/schedule/build.py "$TRAINER"
"$PY" experiments/schedule/build.py "$TRAINER" --mean
(cd .runs/E005 && "$TRAINER/train" rows train.rows 15481 2601 validation.rows) > results/E005-prefix.log
"$PY" experiments/schedule/fork.py "$TRAINER" --deadline "$DEADLINE" > results/E005-fork.log
"$PY" experiments/schedule/audit.py > results/E005-summary.json
"$PY" experiments/schedule/fork.py "$TRAINER" --mean --deadline "$DEADLINE" > results/E008-fork.log
"$PY" experiments/schedule/mean_audit.py > results/E008-summary.json
"$PY" experiments/schedule/confidence.py "$TRAINER" --deadline "$DEADLINE" > results/E007.json
```

The published raw validation BPB uses the unmodified model reader and scorer. E007 fits a single temperature per fold and reports a separate diagnostic score. Alternating rows can belong to the same article. This is a within-validation sensitivity analysis.

Compute is matched across raw arms by construction. Each branch performs the same number of forward, backward and optimizer operations on the same batches. Three arms with shared prefix cost 4551 physical training updates in aggregate. Snapshot averaging, model scoring, and temperature diagnostics add overhead. The single seed does not measure variance across training draws.

## Verify the handoff

From the project root run `shasum -a 256 -c results/schedule.sha256`. This manifest covers the schedule scripts, raw logs and derived scores. Researchbooks currently tracks dependencies between Markdown files, so it cannot detect edits to linked result files automatically. Recheck the manifest before relying on the numbers. The local checkpoint digests are recorded in the fork logs.

Recompute the retrospective lookup with `python3 experiments/schedule/bracket.py`. Compare its output with results/E009.json. This uses the historical observation grid and cannot establish the exact byte count at first crossing.

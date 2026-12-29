# Controlled tails and weight profiles

See [the original build and data setup](README.md) for E005. Reproduce in a separate workspace. Set TRAINER and PY to the absolute paths for that trainer and scoring interpreter. DEADLINE is an authorized Unix timestamp in seconds. Allow room after the cutoff for the last evaluation call to return. Native training checks before each update and Python checks before each score. Use a single local trainer.

## First initialization

Keep the E005 prefix intact. The binary reads it once for each arm. The CPU driver supplies the same contiguous groups of 16 rows as the original run. The only parameter snapshots crossing the pipe are 50 FP32 master tensors per snapshot, in backend order. Each is a single flat vector of 26,747,392 numbers. The final model and both six-point means are formed before converting to BF16 for scoring. The long window takes steps 2751, 2851, …, 3251. The short window takes steps 3001, 3051, …, 3251. The last vector enters both means. The FP32 means are discarded after scoring on seed 42.

```sh
set -eu
mkdir .runs/E010
for f in tokenizer.json manifest.json validation.rows train.rows; do
  ln -s "../E005/$f" ".runs/E010/$f"
done
ln -s ../E005/prefix.safetensors .runs/E010/state.safetensors
sh experiments/schedule/compile.sh "$TRAINER"
"$PY" experiments/schedule/blend.py "$TRAINER" --deadline "$DEADLINE" > results/E010.jsonl
"$PY" experiments/schedule/blend_audit.py E010 > results/E010-summary.json
"$PY" experiments/schedule/annealing.py > results/E014-summary.json
```

E010 ran continuously per branch. E005 used restarts at snapshot boundaries. Use paired E010 scores for the comparison and the E005 discrepancies as numerical checks. The archived driver also supports seed 43, added while the original seed 42 process was running. E014 uses the logged tail rates and reconstructs the common warmup. Its ordering check was devised after observing both endpoints.

## Second initialization

The fresh build changes one initialization seed and starts at step 1 with no optimizer state. The old checkpoint header supplies only evaluation tensor shapes. The first 2601 updates follow the original schedule. There is one linear tail. E012 and E013 reuse this trajectory. Both were specified after inspecting the first linear run and before the second initialization. The three stored .npy files occupy about 307 MiB. They contain model weights without optimizer state. Use them for evaluation only.

```sh
sh experiments/schedule/fresh.sh "$TRAINER"
"$PY" experiments/schedule/blend.py "$TRAINER" --study E011 --arms cooldown --deadline "$DEADLINE" > results/E011.jsonl
"$PY" experiments/schedule/blend_audit.py E011 > results/E011-summary.json
"$PY" experiments/schedule/age.py > results/E012-summary.json
"$PY" experiments/schedule/exposure.py "$TRAINER" --deadline "$DEADLINE" > results/E013-summary.json
```

E012.jsonl is written separately by the E011 driver after the five primary evaluations. The E013 scorer aggregates per-row bits, repeats two previous endpoints and checks both scores before accepting its matched comparison. Row groups are diagnostic, with no assumption that they represent independent articles. The repeated use of validation data precludes treating the smallest observed score as an unbiased estimate of a tuned policy.

## Costs

E010 consumes 1950 new training updates in three continuations. E011 consumes 3251 from scratch. A single deployed training path still uses 3251 updates. Count the aggregate search cost separately. Endpoint selection adds evaluation, memory bandwidth and storage overhead. Each validation pass scores 268,800 targets. The held-out test split is unused.

## Follow-up geometry and schedule design

Run the following from the project root. The first check verifies the original local vectors before rescoring them. A fresh training run can differ numerically, so record new hashes separately when reproducing. The last command enumerates proposals without training.

```sh
shasum -a 256 -c results/E011-weights.sha256
"$PY" experiments/schedule/distance.py "$TRAINER" "$DEADLINE" > results/E016.jsonl
"$PY" experiments/schedule/proposed_pair.py > results/proposed-pair.json
```

With the final distance check, the session used 26 validation passes across E010, E011, E012, E013 and E016, including two repeat measurements. Check the original session artifacts with `shasum -a 256 -c results/streaming.sha256`.

For a CPU-only check from the project root, run `python3 experiments/schedule/verify_streaming.py` with Python 3.10 or later and assertions enabled. It recomputes the summary files, independently reconstructs all row omission ranges and checks the distance metadata. Reproducing model scores requires the external MLX environment.

# Audit of the E027 copyable-only shuffle

Independent code review, 28 December 2026, written while [E027](../experiments/E027.md) was running. This is not evidence about E027's results.

## Scope

**Read:** the frozen E027 protocol and its one prediction (17:47:41 UTC), [weighted.py](../../experiments/schedule/weighted.py) on the `--copyable` path, [weighted.cpp](../../experiments/schedule/weighted.cpp), the reference trainer source `.runs/E011/backend.cpp` (`inputs`, `loss`, `trace`, `update`), `novelty.score`, and `results/E025.json` for the earlier C run's hashes.

**Not read:** `.runs/E027` or any E027 result, log or array. Nothing was run, trained or scored. No test data was used. Statements about the trainer are based on reading the source, not on running it.

## Actionable items first

1. **Check whether the C rerun was deterministic before interpreting e.** E025 recorded the C weight stream as `weights_sha256 = dc15c310…5780` and the model as `067da9bb…d695`. Compare the E027 C hashes with these.
   - If both match, the rerun was bit-exact, so e = 0 and the margins become 0.002 and 0.004. The drift guard then says nothing about variation between students.
   - If the hashes differ, the training run is nondeterministic. The recomputed teacher, also run through MLX, could be a second source of drift. Check whether the `copyable` fraction matches E025's 0.15043617138236312.
2. **The exact R and K assignments cannot be rebuilt later.** Each permutation is a function of the C rerun's weights, the masks, the seed (2601 or 2701) and NumPy's `default_rng` algorithm. The C weights (3251 × 8192 float32, about 106 MB) exist only in RAM. Only their SHA-256 is kept, and the 4 MiB of free disk space rules out saving them. The recorded hashes can confirm an assignment but cannot reconstruct one. Record that limit in the evidence. Also record the NumPy and MLX versions. If the C hash matches E025, a later rerun with the same versions can rebuild the assignment exactly.
3. **I_A does not come from this script.** `weighted.py` scores only C, R and K. The A identity term has to come from an earlier seed-43 scoring. Cite that file and its hash in the evidence. Confirm that it used the same `novelty.score` path with copying turned off: zero gate parameters and zero features, so g = 0.
4. **Variation between permutation draws is not measured.** The guard e is the drift between two C runs. R and K each get one permutation draw and train separately. A gap within max(0.004, 2e) could still come from the particular draw. "Lost" and "retained" therefore hold for this draw and this seed only.

## Review of the code against the protocol

I found no silent defect on the `--copyable` path. The protocol checks map onto the code as follows.

| Protocol requirement | Where it is enforced |
|---|---|
| Seed 43, E011 base, E022-43 teacher | `replica` sets seed 43. The backend has exactly one `random::seed(42)` replaced by 43 and must equal `.runs/E011/backend.cpp` byte for byte. The E022-43 file hash is checked against its JSON. |
| C rerun = E025 C | Same build, same teacher code, `given = u`, same assertions. Only the output directory and the extra arms differ. |
| R among seen labels, seed 2601; K among q>0, seed 2701 | `rng` uses 2701 for K and 2601 otherwise. R gets the `seen` mask and K gets `u > 0`. The teacher asserts `(q·e^z > 0) == (q > 0)`, so `u > 0` is exactly "suffix vote for the true target is positive". |
| Same C weights for both arms | After the C arm, `source = weights`. R permutes `source[j]` from a copy. Before K, the code asserts that `sha256(source)` still equals C's `weights_sha256`. |
| Mask containment | `u[~seen] == 0`, so the copyable labels are a subset of the seen labels. |
| Protected weight one | Unmasked labels are asserted to be 1 before sending. Afterwards `weights[~seen] == 1` for both arms and `weights[u == 0] == 1` for K. C is asserted to have weight 1 wherever u = 0, which is why the unmasked K labels come out as 1. |
| Every echo, sorted multiset | `a == given` and `sort(a) == sort(u)` for every batch. |
| Canonical sum | Present, but it adds nothing: the sorted arrays are identical, so their sums must be too. The echo and multiset checks are what actually protect the run. |
| E021 schedule, 3251 steps | Step and LR columns of the log equal `E021.log`. The trainer runs updates 1–2601 at the warm or constant rate, then updates 2602–3251 linearly down to 3e-5. |
| Bytes | `sizes[train[:, 1:]].sum() == 105960372`, with the same rows read in the same order by the trainer and by Python. |
| No copying in the readout | `score(model, [zeros(517)], val, off, …)` gives g = 0. The validation seen mask is asserted equal to `valid & ~absent`. |

**Alignment, checked by reading the trainer.** The trainer runs in isolated mode with a row pitch of 513, 4 rows per microbatch and 4 microbatches. Microbatch p reads rows 4p..4p+3 of the step's 16-row block and `supplied + p·2048`. Inside `loss`, the weight tensor has shape {2048, 1} and lines up row by row with `logsumexp(logits) − truth`, where the logits are reshaped to {-1, width}. The `used` weights are cleared at the start of each update and appended in p order. `eval(used)` runs before the weights are written. The 8192 echoed floats are therefore in the same order as the Python arrays `train[16j:16j+16]` → `reshape(-1, 8192)`. `shuffled` is set before `bg_start` traces the graph, so the `"D"` binary for R and K uses the supplied weights directly. The weight is `stop_gradient` and the denominator is fixed at 8192. Because a permutation keeps the per-batch sum, R and K have the same total loss scale per batch as C.

**Off-policy concern, considered and dismissed.** R and K receive weights computed from C's own student, not their own. Replaying C's weights unpermuted into the same initialisation and data order would reproduce C up to drift. The weights' origin is therefore not a confound separate from the permutation.

**Storage.** Each arm writes about 2.05 MiB of `.npy` and 0.11 MiB of log. The binary and backend add about 0.15 MiB. That is roughly 6.8 MiB in total, inside the 10 MiB reservation.

## Interpretive limits

- **K breaks three couplings at once.** These are alignment with the student's p, alignment with the teacher odds u = q·e^z, and placement across rows and documents. Within a batch, weights move across all 16 rows. If K loses, the cause is which copyable label gets which weight. That does not identify student difficulty specifically, as the protocol already says.
- **K keeps the copyable weight mass per batch, R does not.** R moves some deficit onto seen labels with no copy vote. "R lost, K retained" therefore places the effect in the mass on copyable labels, not in the per-label assignment.
- **"Seen" means seen since the last boundary token within the row.** This is narrower than what attention can see. Repeats that cross a row boundary count as absent, as in [first mentions](first-mention-errors.md).
- **The scope is one seed, one permutation draw per arm, and the reused validation split.** The frozen forecast in R's seen loss cites E025 D, a different seed-43 run with a full shuffle. That comparison carries D's own drift.

## Falsifiers and next discriminating tests

- If the C hashes match E025 but I_C differs, the scorer or teacher path changed. Stop and diff before reading R or K.
- If `copyable_correlation_to_C` for K is far from 0, or `changed_fraction` is near 0, the permutation did not break the assignment. The K verdict is then uninformative.
- **If K loses**, separate the possible causes:
  - **K-u:** permute within quantile bins of u. This keeps teacher alignment and breaks alignment with p.
  - **Fixed teacher weight:** give every copyable label the weight 1/(1+u). This removes the dependence on p.
  - **Row-local K:** permute within each row. This keeps document placement.
- **If K is retained**, test a second permutation seed for K before attributing the effect to copy support alone.

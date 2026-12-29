# Audit of the repeat-only shuffle before results

This is an exploratory code and design audit, written at 16:07 UTC on 28 December 2026, about two minutes after [E026](../experiments/E026.md) launched. No E026 outputs were read. Nothing was trained, run or downloaded. One CPU check used synthetic numbers only. The audit covers the [driver](../../experiments/schedule/weighted.py) with `--repeat`, the [trainer](../../experiments/schedule/weighted.cpp), the [design](repeat-control.md) and the frozen E026 forecast. Reference values come from [EV029](../evidence/EV029.md) and [E024 metrics](../../results/E024.json).

## Resolution

The teacher pass for the first launch was stopped before any student trained. The guard now compares the totals of the sorted arrays: `np.sort(given).sum(dtype=float) == np.sort(u).sum(dtype=float)`. The driver was then restarted with Unix deadline 1798479569 (17:39:29 UTC).

At 16:12 UTC I checked the guard on CPU using synthetic arrays only. It was taken from the current source and executed in memory, and no files were written. Each 8192-label batch was about 48% seen, and about 31% of seen labels were copyable. Copyable weights were log-uniform, with minimums from 1e-3 to 1e-30.

- **Results:** all 1200 batches passed. Every output was an exact permutation with absent labels at 1. The previous naive sum check would have failed 258 of them.
- **Negative controls:** the guard caught a changed value, a duplicated value replacing the smallest, a tiny weight set to zero and a non-unit absent source weight.
- **Remaining gap:** a corruption that preserved the sum but changed the multiset would pass the pre-send check. The echo check after the update would still catch it, but only after the trainer had already applied one update. `rng.permutation` cannot produce such a corruption, so this is minor.

The original concern is kept below for the record.

## Original concern: the R sum assertion could abort the run

For every batch, arm R asserts `given.sum(dtype=float) == u.sum(dtype=float)` using exact equality (weighted.py lines 139–141). Permuting values changes the order of NumPy's pairwise summation. In float64 that order is irrelevant only when every float32 weight in the batch exceeds about 2⁻¹⁷ (7.6e-6). Batch totals reach 2¹³, and float32 adds 23 fraction bits. C weights are p/(p+u). A copyable label with a low student p and large teacher odds can easily fall below that bound, especially early in training.

In a synthetic CPU check of 8192-label batches with log-uniform copyable weights, the permuted and original sums never differed with a minimum weight of 1e-3. They differed in 85 of 300 batches with a minimum of 1e-6 and 109 of 300 with a minimum of 1e-9. One mismatch over 3251 updates raises AssertionError and kills R. C′ results would survive, since E026.json is written after C′. If so, that would be a code failure. It would say nothing about the hypothesis.

The test is redundant. The echo check already requires `np.sort(a) == np.sort(u)`, which proves the multisets are equal and therefore the sums too. Replace the sum check with an order-independent comparison, such as the sorted check alone or `math.fsum`, before R starts. Alternatively, accept the abort risk. Neither choice changes the treatment.

## Code matches the protocol

- **Mask.** `seen_mask` adds the input tokens since the last special (id ≥ 8189) to a set and tests the next token. This matches visible-row history. On validation it is checked for equality with `valid & ~absent` from E019, and on training it is checked for `u > 0 ⊆ seen`. Special targets are never seen, so they keep weight 1.
- **Alignment.** u, seen and the returned weights all use `reshape(-1, 8192)` over consecutive groups of 16 rows. The trainer writes four microbatch weight blocks in order p = 0…3. The C-arm bound `a ≤ 1/(1+u)` with `a = 1` where u = 0 would detect any misalignment between u and the trainer positions. The u ⊆ seen check also links the mask to the same layout.
- **Treatment.** C′ sends u, and the trainer computes p/(p+u) from the live student. R permutes C′'s *realized* weights (`source = weights` after C′) inside the seen positions, using `default_rng(2601)`. It runs the trainer in D mode, so the supplied weights are used directly. The weights it echoes back must match exactly. The checks keep absent weights at 1. Logs compare steps and rates with E020. The loss denominator is unchanged, so R keeps C′'s per-batch effective learning rate.
- **Scoring.** Copy activation is zero, the identity, seen and absent-mass terms add up to the overall score, and the fixed 5% path reproduces the E022 value.

## Inferential limits

1. **e may only measure nondeterminism.** C′ is the same seed and code as E024 C. The `rng` seed change affects only R. If MLX is deterministic, C′ equals C bit for bit, so e = 0 and the thresholds fall to their floors of 0.002 and 0.004. The driver records, but does not compare, the digests against E024 C (`model_sha256` ea231de8…, `weights_sha256` 65395f91…). Compare them first. A zero e does not mean training noise is zero.
2. **The floors sit near the known perturbation.** D trailed A on absent identity by 0.004341 even though D has no absent emphasis. The generic verdict requires |I_R − M| ≤ 0.002, which is tighter than that. The targeting verdict requires a gap above 0.004, which is about equal to it. With I_A − M ≈ 0.0146, ρ ≤ 0.3 means that R gains at most about 0.0044 over A. Therefore a "targeting" result on one seed is compatible with R gaining nothing beyond run-to-run perturbation. A "mixed" result may reflect noise rather than an intermediate mechanism.
3. **A is a different run.** I_A comes from the earlier ordinary model, not from this driver, so ρ inherits differences between runs as well as treatment differences.
4. **R still changes several things at once.** Relative to C, R moves the weight deficit from copyable labels (about 31% of seen labels) onto mostly non-copyable repeats such as frequent function tokens. It also severs the link between each weight and the student's own p, which C maintains online. Support, frequency and p-alignment remain entangled. A copyable-only shuffle would separate alignment from support.
5. **Secondary prediction.** The frozen forecast adds "R seen within 0.015 of D", but the E026 protocol body omits it. Treat it as part of the forecast, not as a void condition. The reference values are D seen at 0.436231 and C seen at 0.485651.

## Remaining issues after the restart

- **Digest comparison.** The C′ digests are still not compared automatically with E024 C. Do this before reading e (limit 1).
- **Time margin.** The E024 timings for teacher, C and R plus the Python mask pass total about 76 minutes from a launch near 16:10. That leaves roughly 13 minutes for two validation scorings before the 17:39:29 deadline. If time runs out, the deadline assertion stops R. In that case only C′ would be reported, so the result would be inconclusive by design rather than a test.
- **Thresholds.** Limits 2–4 are unchanged. The protocol is frozen, so they constrain interpretation and should not be revised.

## What would change the reading

- If the C′ digests differ from E024 C and e exceeds 0.003, the result is inconclusive by rule. In that case, replicate on seed 43 instead of reading ρ.
- If R aborts on the sum assertion, that is an implementation failure. Rerun with the corrected check. Do not record the run as a failed test of the hypothesis.
- Copyable-only shuffling could separate alignment from support. Suppose copyable-only shuffling keeps C's gain while R loses it. Then support, not p-alignment, would be the operative difference, and the targeting reading would narrow to "copyable support". Suppose instead that both lose it. Then alignment with the student's own p would matter.
- If a seed 43 repeat reverses the sign of I_R − M, any one-seed verdict is withdrawn.

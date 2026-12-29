# Within copyable labels: vote strength or baseline confidence?

Exploratory qualitative design, 28 December 2026, written while [E027](../experiments/E027.md) was running. No E027 output was opened, and the progress log was not read. Inputs were `.runs/E005/validation.rows`, `.runs/E005/tokenizer.json`, `results/E019.npz` (cache and the `43` array, A43) and the pre-existing seed 43 E025 losses `results/E025-C.npy` and `results/E025-D.npy`. Everything ran on CPU and read-only, and nothing was recorded with `predict`. This chapter is not evidence about E027 and does not change its frozen criteria. The author had read the E025 results in [EV030](../evidence/EV030.md) and the E026 results in [EV031](../evidence/EV031.md) beforehand. Related: [repeat control](repeat-control.md) · [repeat examples](repeat-examples.md) · [F028](../findings/F028.md) · [F029](../findings/F029.md) · [Q008](../questions/Q008.md).

## What K changes

C gives each training label the detached weight w = p/(p + g q/(1−g)). Here p is the evolving student's target probability, g the frozen E022-43 gate and q the share of suffix-match successors equal to the true target. Labels with q = 0 keep weight 1. K takes C's realized weights in each 8192-label batch and permutes them only among labels with q > 0. R permutes them among all seen labels. So C and K differ only in which copyable label gets which weight. K keeps the copyable multiset, the per-batch sum and weight 1 everywhere else. It breaks the link between an individual weight and that label's q and student p.

Two indicators could organize the effect of breaking that link:

- **Correct suffix vote strength q.** The weight falls as q rises at fixed p. If C's realized weights tracked q, K moves weight from weak-vote to strong-vote labels.
- **Baseline confidence p.** The weight falls as p falls at fixed q. The student's p during training was not saved. The diagnostic uses frozen A43 confidence, exp(−A43 nats), as a pre-existing proxy. It is only a proxy. C's own p can stay low exactly where A43 is confident, because C is the student being downweighted.

The diagnostic asks which indicator organizes K − C, R − C and K − R within copyable validation positions. Validation positions are never trained. A difference there shows what each arm learned to do in such contexts, not the weight such a label received.

## Groups

Copyable means valid (target < 8189, byte size > 0, n > 0), seen (r > 0) and q > 0. Every q > 0 position is seen, so there are 40,388 copyable positions out of 129,290 seen and 268,740 valid. Strength uses q directly: strong q = 1, mid 0.5 < q < 1, weak 0 < q ≤ 0.5. Confidence cuts A43 at 0.3 and 1.8 nats, the rounded tertiles (0.290, 1.782) over copyable positions. The 3 × 3 grid is reported in full. The four corners carry the contrasts.

| Cell | Positions | Rows | Mean A43 nats | Mean q | Share k ≥ 2 | Illustrative C weight |
|---|---:|---:|---:|---:|---:|---:|
| strong, conf | 11,667 | 525 | 0.072 | 1.000 | 0.64 | 0.946 |
| strong, midc | 6914 | 525 | 0.887 | 1.000 | 0.56 | 0.880 |
| strong, unc | 6095 | 522 | 4.360 | 1.000 | 0.68 | 0.340 |
| mid, conf | 715 | 318 | 0.073 | 0.701 | 0.18 | 0.962 |
| mid, midc | 809 | 313 | 0.901 | 0.684 | 0.16 | 0.913 |
| mid, unc | 387 | 208 | 4.055 | 0.689 | 0.33 | 0.470 |
| weak, conf | 1217 | 466 | 0.075 | 0.403 | 0.33 | 0.978 |
| weak, midc | 5717 | 525 | 1.085 | 0.301 | 0.11 | 0.954 |
| weak, unc | 6867 | 525 | 4.200 | 0.254 | 0.17 | 0.592 |

The illustrative weight plugs frozen A43 p and a fixed g = 0.05 into the C formula. [Repeat control](repeat-control.md) showed that this understates the realized intervention about threefold. The realized copyable mean was 0.413 on seed 43. It is shown only to give the direction expected from frozen confidence. The grid balances A43 within each confidence column (0.072 versus 0.075, 4.36 versus 4.20 nats). Overall, log q and A43 correlate at −0.29 over copyable positions, which is why the cells are crossed rather than read off one axis.

Contrasts on per-position differences d = X − Y in nats, with negative X − C meaning X has the lower loss:

- conf_effect_strong = d[strong, unc] − d[strong, conf], and the same for weak
- strength_effect_unc = d[strong, unc] − d[weak, unc], and the same for conf
- interaction = conf_effect_strong − conf_effect_weak

Uncertainty comes from 2000 row bootstrap resamples. A continuous proxy z = log q + A43 nats is rank-equivalent to the C weight deficit under any fixed g. It is reported in quintiles. Context cells cover the whole copyable class, seen labels with q = 0, and absent labels. C − Cref, the E027 C rerun against E025 C, is the within-seed numerical floor.

## A pre-existing indicator from E025

The self-test uses only E025 assets. C is E025 C, the R stand-in is E025 D (all-label shuffle, copyable mean 0.911) and the K stand-in is A43 (unweighted). These numbers were not hidden from the design. They predate E027 and shape the anticipated effects below.

| Cell | D − C mean (median) | D − C share negative | A43 − C mean (median) |
|---|---:|---:|---:|
| strong, conf | −1.357 (−0.360) | 0.84 | −1.371 (−0.367) |
| strong, unc | −1.308 (−0.502) | 0.70 | −0.992 (−0.422) |
| weak, conf | −0.125 (0.000) | 0.48 | −0.167 (0.000) |
| weak, unc | −0.244 (−0.099) | 0.58 | −0.213 (−0.090) |

In E025, vote strength organizes C's loss and frozen confidence does not. For D − C, the confidence effect at strong votes was +0.049 (95% CI −0.065 to 0.166). The strength effect was −1.064 at uncertain positions and −1.232 at confident ones. On strong-vote positions that A43 finds easy, C's median loss was 0.45 nats. 28.3% of those positions exceeded 2 nats under C, compared with 0.07% under D. That gap is flat across suffix length (C − D 1.32, 1.34, 1.43 and 1.40 nats for k = 1 to 4). C fails on easy copies as much as on hard ones. One reading is that C's own p on copy targets stayed low throughout training, so its realized weights tracked q far more than A43 confidence would suggest. The training weights were not saved, so this remains an inference. Cell means are dominated by tails, so medians and signed shares are reported beside them.

## Anticipated effects

These are expectations, not frozen forecasts. Their basis is the C formula and the E025 indicator.

1. **K − C on copyable cells.** K gives every copyable label the batch's copyable weights at random, about 0.41 on average, whatever its q. If C's weights tracked q, K raises the weight on strong-vote labels and lowers it on weak-vote labels. Expect K − C to be negative in both strong cells, with similar size in the conf and unc columns. In weak cells expect it near zero or positive. So strength_effect should be clearly negative in both columns and conf_effect_strong near zero.
2. **K versus R.** R gave copyable labels about 0.82 on seed 42 and spread the remaining deficit over other seen labels. Expect K to fall between C and R in strong cells, so K − R ≥ 0 there. On weak cells expect K − R ≥ 0 too, because K lowers their weight and R barely does. K's share of R's strong-unc recovery, (K − C)/(R − C), sits between 0 and 1. A share near 1 means copy completion saturates at moderate weight.
3. **Outside copyable labels.** Seen labels with q = 0 and absent labels keep weight 1 in both C and K, so K − C there should stay near the C − Cref floor. R lowered seen q = 0 weights to about 0.82, so R − C on seen q = 0 positions may be positive.
4. **Mapping to E027 verdicts, read only after E027's own criteria.** If K loses the identity gain, the strong cells should show K approaching R. That would mean the gain needed near-zero weight specifically on strong copies. If K retains the gain, either the strong cells show K ≈ C, so the copyable-wide 0.41 average suppresses copy learning by itself, or K recovers copies and the identity gain nonetheless survives. The second case would separate the identity gain from failure to copy.

## Falsifiers

These are descriptive guides for reading the JSON. They are not frozen criteria. "Beyond floor" means the bootstrap CI excludes zero and the magnitude exceeds twice the matching C − Cref contrast. The script reports this flag for every contrast.

- **Strength does not organize K − C:** neither strength_effect is beyond floor. Then the q-alignment reading of anticipated effect 1 fails.
- **Frozen confidence organizes instead:** conf_effect_strong is beyond floor and larger in magnitude than strength_effect_unc. That would contradict the E025 indicator and point to student difficulty rather than vote strength.
- **Uniform shift:** all four corner means for K − C have the same sign and lie within 20% of each other. Then K changed copying globally, not according to which labels it reweighted.
- **Spillover:** K − C on seen q = 0 or absent positions is beyond floor with magnitude above 0.02 nats. Weights are identical there, so this would be an indirect representational effect, and the copyable cells could not be read as local.
- **Uninformative floor:** C − Cref strong-cell means exceed 0.1 nats, or the C − Cref contrasts match K − C in magnitude. E027's drift guard concerns identity, not these cells, so it can pass while this diagnostic fails.
- **Panel disagreement:** the corner medians disagree in sign with the panel's corner means. Then treat the panel as anecdote only. With four items per corner this is likely and does not override the aggregate.

## Concrete examples

Selection was systematic. For each corner in the order strong-unc, strong-conf, weak-unc, weak-conf, a single `default_rng(2702)` permuted that cell's positions in row-major order. The first four with distinct rows were kept. Nothing was picked by hand. The script reproduces the draw. Entries are zero-based `[row, t]`, and loss index t scores `rows[row, t+1]`. ↵ marks ` \n`. Excerpts show the last nine tokens of visible history. E025 C and D losses are in nats and come from the self-test.

| Corner | [row, t] | Context → target | Votes (successors at matches) | k | q | A43 | E025 C / D |
|---|---|---|---|---:|---:|---:|---:|
| strong, unc | [44, 129] | "…valley excessive , and evacuated Tag" → `aun` | aun | 2 | 1 | 6.574 | 11.224 / 9.853 |
| strong, unc | [321, 17] | "…football team = ↵ The 1888 – 89" → ` New` | New | 4 | 1 | 4.532 | 6.824 / 5.438 |
| strong, unc | [253, 253] | "…pace , gains 5 @,@ 300 feet (" → ` 1` | 1, 1, 1 | 2 | 1 | 1.992 | 1.686 / 1.786 |
| strong, unc | [469, 390] | "…points on 8 @-@ for @-@ 11 shooting with" → ` three` | three | 1 | 1 | 5.180 | 4.717 / 4.991 |
| strong, conf | [78, 171] | "…V. Montgomery , former U" → `.` | ., . | 1 | 1 | 0.006 | 0.012 / 0.007 |
| strong, conf | [14, 433] | "…. Roode was the next to qual" → `ify` | ify | 2 | 1 | 0.172 | 0.010 / 0.061 |
| strong, conf | [45, 508] | "…heard by the Supreme Court of the Cz" → `ech` | ech, ech | 3 | 1 | 0.004 | 0.030 / 0.001 |
| strong, conf | [330, 335] | "…Ranger Regiment Association found no record of Church" → `ill` | ill ×6 | 1 | 1 | 0.001 | 0.227 / 0.000 |
| weak, unc | [324, 496] | "…supply lines . Meanwhile , the survivors of the" → ` Japanese` | east, Japanese | 2 | 0.5 | 2.924 | 3.468 / 2.838 |
| weak, unc | [452, 102] | "…infiltrated through a gap between the" → ` east` | Mar, Par, east, ridge, r, exposed, same | 1 | 0.143 | 6.043 | 6.371 / 6.426 |
| weak, unc | [355, 153] | "…which are carried by the females for up to" → ` a` | the, a | 1 | 0.5 | 4.174 | 3.950 / 4.487 |
| weak, unc | [493, 509] | "…, closed three years later , in 1992 ." → ` However` | 14 successors, one However | 1 | 0.071 | 4.944 | 4.933 / 4.927 |
| weak, conf | [66, 260] | "…completion of the brickwork at the top of" → ` the` | red, o, the, the | 1 | 0.5 | 0.246 | 0.250 / 0.458 |
| weak, conf | [10, 335] | "= = Schedule and results = =" → ↵ | =, 2011, =, ↵, R, ↵, Sc | 2 | 0.286 | 0.000 | 0.000 / 0.006 |
| weak, conf | [138, 260] | "…Miami , Florida . During his years in Miami" → ` ,` | Military, , | 2 | 0.5 | 0.204 | 0.175 / 0.260 |
| weak, conf | [223, 89] | ". ↵ = = = Other sports = =" → ` =` | =, Other | 2 | 0.5 | 0.001 | 0.001 / 0.001 |

The draw shows what the cells contain. Strong-unc holds name pieces and repeated phrases where the earlier instance is the only evidence (*Tag|aun*, *1888 – 89 New*). Strong-conf holds word completions and repeated abbreviations the baseline already predicts. Weak cells hold function words, punctuation and layout with many competing successors. Two strong-unc items have short or single matches ([469, 390] k = 1, [253, 253] after "(" in a repeated unit pattern). Strong-conf medians are near zero for every arm. The large strong-conf mean gap in E025 came from a minority of positions such as [330, 335], where C put 0.227 nats on a six-fold-confirmed piece that A43 and D got almost free.

## Selection limits

- **Label-dependent groups.** q depends on the true target, so cells condition on the label. That suits a diagnostic, but q is not a prefix-only feature, and the cells cannot be used for gating.
- **Frozen confidence is not training confidence.** A43 is the unweighted seed 43 endpoint. C's weights used the evolving student's p, which was not saved. The E025 indicator suggests the two diverge most on easy copies.
- **Composition differs across strength columns.** Strong cells have more k ≥ 2 (0.64 to 0.68 versus 0.17 to 0.33) and fewer competing successors by construction. Their mean position is 10 to 35 tokens earlier. In the draw, strong cells held more word-internal and name pieces and weak cells more grammar and layout tokens. Token classes were not tabulated by cell. The strength contrast therefore also mixes token type and match length. It does not hold the token fixed. The [repeat examples](repeat-examples.md) do that for supported versus unsupported positions.
- **Ceiling.** Conf cells have mean A43 near 0.07 nats. Any arm that copies well sits near zero there, which limits how negative a difference can get against a good arm and leaves the tails to carry the mean.
- **Tails.** Cell means are driven by a minority of positions with several nats of loss. Medians and signed shares accompany every cell.
- **Examples are anecdotal.** Four per corner from one seeded draw is enough to show what kinds of context fall in each cell, not to estimate effects.
- **Not blind to E025.** The groups were fixed after viewing E025 C and D on this grid. Anticipated effect 1 follows from that view. Only E027 outputs were unseen.
- **Reuse.** One seed, and the 525 validation rows have been reused since E019. Raw losses only, with copying off. The fixed 5% rule is not part of this diagnostic.

## Running it

From the sample-efficiency root, with C the E027 rerun, R the seen-label shuffle and K the copyable-label shuffle, each a (525, 512) float array of raw validation NLL in nats:

```sh
PYTHONDONTWRITEBYTECODE=1 nice -n 19 \
  ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python -B -I \
  experiments/schedule/copyable_contexts.py C.npy R.npy K.npy \
  --c-ref results/E025-C.npy --labels C R K
```

The [script](../../experiments/schedule/copyable_contexts.py) writes nothing and prints one JSON object. It asserts the A43 plain score (1.330483 BPB), the class totals, every cell size, the reproduced example draw with identities, k, q and A43, and a zero X − X contrast. With no paths it self-tests on the E025 assets and also asserts the E025 C and D plain scores (1.354206, 1.332672). The self-test output matches the E025 table above.

## Addendum: C rerun stability, before any R or K inspection

Exploratory check added after `results/E027-C.npy` became available. This compares the E027 C rerun (C1) with E025 C (C0) only. No R or K file was opened. A43 and E025 D come from the pre-existing assets above. The groups, cut points, examples and falsifiers were left unchanged. This is not an E027 verdict. CPU only, read-only.

**Overall.** C1 scored 1.353896 plain BPB, compared with 1.354206 for C0. The arrays are not identical. Over valid positions the correlation is 0.9905. The median absolute per-position change is 0.17 nats, the 99th percentile 1.42.

**Strata.** Here d = C1 − C0 in nats, and the CI comes from the same 2000-row bootstrap. The p90 column gives the 90th percentile of |d| within the cell. The last column compares each mean with the E025 D − C gap in the same cell.

| Cell | Mean d [95% CI] | Median d | p90 \|d\| | \|mean d\| / \|E025 D − C\| |
|---|---|---:|---:|---:|
| strong, conf | −0.007 [−0.024, 0.012] | 0.000 | 0.66 | 0.005 |
| strong, unc | −0.006 [−0.023, 0.010] | 0.004 | 0.80 | 0.005 |
| weak, conf | 0.000 [−0.006, 0.007] | 0.000 | 0.10 | 0.002 |
| weak, unc | 0.002 [−0.007, 0.011] | −0.001 | 0.53 | 0.008 |
| all copyable | 0.001 [−0.007, 0.008] | 0.000 | | 0.001 |
| seen, q = 0 | 0.002 [−0.000, 0.005] | 0.000 | | 0.05 |
| absent | −0.003 [−0.006, −0.001] | −0.001 | | 0.02 |

Every contrast is near zero, with CIs spanning it: conf_effect_strong +0.0002, conf_effect_weak +0.002, strength_effect_unc −0.008, strength_effect_conf −0.007 and interaction −0.002 nats. The E025 pattern on strong votes therefore reproduced. In strong-conf positions, 28.3% exceeded 2 nats under each C, and 26.4% did so under both. The failure on easy copies is a stable property of C at this seed, not numerical noise. Three of the 12 strata have CIs excluding zero: mid-conf +0.038 (715 positions), strong-midc +0.016 and absent −0.003. These are about what chance would produce across 12 intervals, and each is under 5% of the matching E025 D − C gap. Treat them as noise unless R or K moves the same way by much more.

**Panel stability.** An item can support a later arm contrast only if two conditions hold. First, the sign of A43 − C must agree between C0 and C1. Second, the contrast must exceed its cell's p90 |d|: 0.80 nats for strong-unc, 0.66 strong-conf, 0.53 weak-unc and 0.10 weak-conf. Ceiling items serve only as null controls.

| Item | C0 → C1 | d | A43 − C sign | Use |
|---|---|---:|---|---|
| [44, 129] `aun` | 11.224 → 11.085 | −0.14 | − / − | **Interpretable.** C is about 4.5 nats worse than A43 in both runs. |
| [321, 17] ` New` | 6.824 → 7.404 | +0.58 | − / − | Cautious. Sign is stable, but the rerun moved 0.58 (81st percentile of the cell). Only contrasts above about 1 nat count. |
| [469, 390] ` three` | 4.717 → 4.653 | −0.06 | + / + | Stable but uninformative so far. C beats A43 in both runs, and the E025 D − C gap (0.27) was below the cell's p90. |
| [253, 253] ` 1` | 1.686 → 2.000 | +0.31 | + / ≈0 | **Reversal.** C's edge over A43 vanished. Do not interpret. |
| [330, 335] `ill` | 0.227 → 0.159 | −0.07 | − / − | Anecdotal. Sign is stable, but the size is below the cell's p90. |
| [14, 433] `ify` | 0.010 → 0.018 | +0.01 | + / + | Stable and small. Below p90. |
| [78, 171] `.`, [45, 508] `ech` | ≤ 0.05 both | ≤ 0.02 | ceiling | Null controls only. |
| [324, 496] ` Japanese` | 3.468 → 3.298 | −0.17 | − / − | Marginal. Only contrasts above 0.53 count. |
| [452, 102] ` east` | 6.371 → 5.722 | −0.65 | − / + | **Reversal** at the 94th percentile of the cell. Do not interpret. |
| [355, 153] ` a` | 3.950 → 4.182 | +0.23 | + / ≈0 | **Reversal.** Do not interpret. |
| [493, 509] ` However` | 4.933 → 5.074 | +0.14 | ≈0 / − | Sign is unstable because C ≈ A43. Do not interpret. |
| [66, 260] ` the` | 0.250 → 0.200 | −0.05 | ≈0 / + | Small flip at the 82nd percentile of the cell. Do not interpret. |
| [138, 260] ` ,` | 0.175 → 0.182 | +0.01 | + / + | Stable. Only contrasts above 0.10 count. |
| [10, 335] ↵, [223, 89] ` =` | ≈ 0 both | ≈ 0 | ceiling | Null controls. Any R or K move above 0.10 nats there would be surprising. |

Only [44, 129] is firmly interpretable. [321, 17] and [469, 390] are conditionally usable, and the four ceiling items are nulls. Weak-unc is the least stable corner. Three of its four items changed sign against A43, or nearly so. Across strong-unc and weak-unc, about 5% of positions with |A43 − C0| > 0.3 flip sign between runs, compared with 0.1% or less in the conf cells. Items in uncertain cells where C and A43 are close are mostly noise at the single-position level.

**Caveats.**

- C0 and C1 share seed, data order, teacher and weight rule. C1 − C0 measures run-to-run numerical nondeterminism, not variation across seeds or teachers. It understates the uncertainty for any claim beyond seed 43.
- R and K are coupled to C1's realized weights, not C0's. C1 − C0 is still only a proxy for each arm's own nondeterminism.
- The floor has one pair. A single rerun cannot estimate tail stability, and the p90 thresholds are rough.
- Stratum means are tail-dominated. Stability of means near zero does not imply stability of individual tail positions, and the 26% joint overlap of C > 2 nats leaves some movement in the tail.
- The interpretability rule was set after seeing C1 − C0 but before any R or K output. It is a reading convention, not a frozen criterion.

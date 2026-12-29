# Is targeted weighting copy-specific or a shift toward absent targets?

Exploratory design analysis, 28 December 2026. Written while [E025](../experiments/E025.md) was running. No E025 outputs were inspected. No predictions were recorded with `predict`, and nothing here is evidence about E024 or E025. The validation numbers below illustrate the weight contrast only: they come from frozen seed 42 losses and the cached E019 votes, not from any trained student. [Targeted weighting](../findings/F027.md) · [E024 measurements](../evidence/EV029.md) · [Fixed suffix rule](../findings/F022.md) · [Conditional scoring](../findings/F026.md) · [Training question](../questions/Q008.md) · [Strategy](../reflections/R008.md)

## The ambiguity left by E024

C lowered the weight only on training labels with a positive copy vote. Those were 15.04% of positions, with mean weight 0.4236. Every other label kept weight 1. D shuffled the same weights across all 8192 targets in each batch ([EV029](../evidence/EV029.md)). So C differs from D in two ways at once:

1. **Copy-specific:** the weight deficit falls on copyable labels and tracks the student's own p.
2. **Generic emphasis:** every locally absent target keeps weight 1 while seen targets lose weight. In D, absent targets also drop to a mean of about 0.913.

The absent-identity gain can come from either route. One observation favors taking the second seriously: D scored 0.004341 BPB worse than A on absent identity (0.821812 vs 0.817471), even though D has no absent-vs-seen emphasis. That gives a sense of run-to-run perturbation size. A one-seed contrast smaller than this should not be read as mechanism.

## Proposed control: shuffle within repeats only

Arm **R** takes C's realized weights in each batch and permutes them only among labels whose token already appears in the row's visible history. These are the "seen" targets of the [E023 partition](../evidence/EV028.md). Absent targets keep weight exactly 1, as in C. The three arms then form a ladder in which only the scope of the shuffle changes:

| Arm | Shuffle scope | Holds fixed relative to C |
|---|---|---|
| C | none | everything |
| R | seen targets within the batch | weight multiset, per-batch sum, absent weight = 1 |
| D (existing) | all 8192 targets | weight multiset, per-batch sum |

"Weighting copyable examples" is C. "Weighting repeats" is R. "Weighting all tokens" is D. A uniform version, with every seen label at the batch's seen-mean weight, matches R on class means but drops the exact multiset. Prefer R.

**Why R needs a rerun of C.** E024 kept C's weights in RAM and did not save them. R therefore needs a fresh C′ in the same driver: teacher pass, then C′ with its weights held in memory, then R. C′ is also a within-seed numerical replicate of C. Its gap from C sets the noise floor this decision needs.

## Exploratory feasibility checks on validation

These are CPU-only, read-only, and nothing was written:

- **Mask matches E019.** A vectorized mask ("target token occurred since the last special token in the row") exactly matched the E019 recency>0 mask on all valid validation positions. Every copyable position lay inside it. On all 52,016 training rows the mask takes about 3 s, so no teacher pass is needed to build it.
- **No class-composition shift.** Copyable fraction is 0.1504 in train vs 0.1503 in validation. Seen fraction is 0.4816 vs 0.4810. The copyable/seen ratio is 0.312 in both.
- **Large shift in magnitude.** With frozen endpoint p and a fixed 5% gate, the illustration gives mean weight 0.969 and copyable weight 0.79. C's realized values were 0.913 and 0.42. The illustration therefore understates the real intervention about threefold. The structural pattern holds regardless:

| Arm (illustrative) | Mean w on copyable / seen-noncopyable / absent | Share of total deficit on copy / seen-nc / absent | corr(w, p) on copyable | Absent share of Σ w(1−p) |
|---|---|---|---|---|
| C | 0.793 / 1 / 1 | 1.00 / 0 / 0 | +0.66 | 0.594 |
| C shuffled within copyable | 0.793 / 1 / 1 | 1.00 / 0 / 0 | +0.01 | 0.586 |
| R | 0.936 / 0.935 / 1 | 0.31 / 0.69 / 0 | −0.01 | 0.590 |
| D | 0.970 / 0.969 / 0.969 | 0.15 / 0.34 / 0.52 | 0 | 0.574 |

All permuted arms passed the sorted-multiset and per-batch-sum equality checks.

**Accounting caveat.** Matching weights does not match gradient signal. C's deficit tracks low student p, so per unit of weight it removes more first-order signal from seen labels than R does. As a result, C vs R mixes support (copyable vs any repeat) with p-alignment. A fourth arm that shuffles only within copyable positions separates the two, at the cost of one more training.

## Predictions to freeze before any run

These are on seed 42. I is the absent-identity contribution in BPB (lower is better). Ī_C is the mean of C and C′. ρ = (I_A − I_R)/(I_A − Ī_C) is the share of C's gain over A that R keeps.

- **Generic emphasis supported:** ρ ≥ 0.7 and |I_R − Ī_C| ≤ max(0.002, 2|I_C − I_C′|).
- **Copy-specific supported:** ρ ≤ 0.3 and I_R − Ī_C > max(0.004, 2|I_C − I_C′|).
- **Inconclusive:** anything in between, or |I_C − I_C′| > 0.003. Then replicate C′ and R on seed 43 under the E025 assets. Do not move the thresholds after the first result.
- **Secondary prediction on seen targets:** C lost about 0.05 BPB on seen tokens relative to D. If that loss comes from p-aligned deficits, R's seen contribution should land within 0.015 of D's. If R's seen loss approaches C's, the damage comes from the total weight removed from repeats, not from targeting.

**Design falsifiers.** Any of these voids the run rather than answering the question:

- a copyable training label outside the seen mask
- an R weight ≠ 1 on an absent label
- R weights failing sorted equality with C′ in any batch
- trainer-echoed weights differing from those supplied
- log columns 0–1 differing from E020

## Algorithm

This follows the [E024 driver](../../experiments/schedule/weighted.py). R reuses D's supplied-weights path, so the patched trainer needs no change.

```
u    = teacher(train, E005 base, E022-42 gate)       # RAM, 3251 × 8192 float32, charged separately
seen = seen_mask(train)                              # CPU; assert (u > 0) ⊆ seen for every batch
C′   : stream u through the C path, keep w_C′[j] in RAM; compare the weight digest with E024
R    : v = w_C′[j].copy(); m = seen[j]; v[m] = permutation(v[m]) with a new fixed seed
       assert sort(v) == sort(w_C′[j]), v[~m] == 1, echoed weights == v
score C′ and R with the E023 scorer (copy activation off), absent mask from E019, all 525 validation rows
report overall, identity, top one, seen, absent mass and mean weight by class for each arm
```

## Tradeoffs and costs

| Option | GPU time (M4) | What it answers | Weakness |
|---|---|---|---|
| C′ + R (recommended) | ~552 s teacher + ~1989 s + ~1975 s ≈ 77 min plus scoring | copy-specific vs generic emphasis; C′ gives the noise floor | mixes support with p-alignment |
| C′ + R + copyable-only shuffle | ≈ 110 min | also separates alignment from support | 33 min more; still one seed |
| Online R with permuted teacher odds, no C′ | ≈ 42 min | cheaper | realized total weight differs from C, which reintroduces the emphasis confound |
| Uniform seen weight from E024's global mean, no teacher | ≈ 33 min | cheapest | matches only the global sum, not per batch or per step; no noise floor |

- **Storage.** The S011 ledger records 2025 of 2048 MiB used. Saving w_C′ (about 106 MB) is not possible. The design keeps u, w_C′ and the mask (about 240 MB) in RAM and writes only logs, JSON and the build (well under 1 MiB). Recheck headroom before launch.
- **Compute and bytes.** Each student reads the same 105,960,372 bytes in the same order and schedule as E024. The teacher pass and C′ are research overhead and do not support milestone claims.
- **Scheduling.** Run one trainer at a time, after E025 finishes.

## Leakage and scope

- Training weights use only training labels and their visible history, as C already does. The evaluation partition is fixed in advance and is the same for every arm.
- The 525 validation rows have been reused since E019, so any result is exploratory, and one seed cannot identify every cause.
- No test data is involved.
- The question is narrower than [Q008](../questions/Q008.md). A copy-specific result would favor learning to defer to a copy mechanism. A generic result would point toward a cheaper reweighting of absent targets that needs no teacher, whose cost on seen tokens would then need its own trade study.

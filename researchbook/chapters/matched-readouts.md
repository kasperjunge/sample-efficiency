# Why does C with fixed copying tie A but trail joint B?

Exploratory analysis, 28 December 2026. Retrospective and descriptive. It has no frozen forecast and must not be read as a test of [E025](../experiments/E025.md). It used the CPU only, with no training, no inference, no test data and no fitting on validation. The copy rule is exactly the E019 rule: 5% copy weight wherever a suffix match exists. The D arm was not used. Inputs:
- [C per-target losses](../../results/E025-C.npy), SHA-256 `be1d19d5…ea34390`
- [A43 raw losses and the suffix cache](../../results/E019.npz)
- the [E025 summary](../../results/E025.json)
- the article segmentation in [article_novelty.py](../../experiments/schedule/article_novelty.py), described in [local novelty](local-novelty.md)

The analysis was run inline and wrote no files. It recomputes C fixed at 1.311233 and A43 fixed at 1.311414 BPB, matching E025 and [E022](../evidence/EV027.md) exactly.

## Short answer

The tie is no sign that the two models behave alike. It is two large systematic effects that happen to cancel almost exactly.

- **Where C loses:** about 0.025 BPB on seen targets that the suffix rule votes for.
- **Where C wins:** about 0.022 on absent targets and 0.003 on seen targets without a vote.
- **What this means for B:** the ranking reverses when we hold the readout fixed.
  - Under the same 5% rule, C's decoder beats B's decoder: 1.311233 vs 1.316882 ([EV026](../evidence/EV026.md)).
  - On the conditional absent-identity score C also edges out B: 0.807310 vs 0.809868, from [E025](../../results/E025.json) and [E023](../../results/E023.json).
  - B wins overall at 1.285140 with its learned gate. This comparison cannot separate average gate strength from context sensitivity and co-adaptation.

## Stratification

The table shows C's saving over A43 under the fixed rule, in BPB over all 1,085,549 content bytes. Positive means C is better. Error bars come from the 60-article jackknife, which captures validation sampling only.

| Stratum | Targets | A43 fixed | C fixed | Saving | Jackknife SE |
|---|---:|---:|---:|---:|---:|
| Seen, suffix vote for target (q > 0) | 40,388 | 0.0693 | 0.0946 | −0.0253 | 0.0025 |
| Seen, match exists but no vote for target | 35,191 | 0.1733 | 0.1728 | +0.0005 | — |
| Seen, no suffix match | 53,711 | 0.1790 | 0.1762 | +0.0028 | — |
| Absent, match exists (both pay −log 0.95) | 53,387 | 0.4102 | 0.4020 | +0.0082 | — |
| Absent, no match | 86,123 | 0.4797 | 0.4657 | +0.0140 | — |
| **All** | 268,800 | 1.3114 | 1.3112 | **+0.0002** | 0.0025 |

The seen-target cost comes only from true copy support. Tokens that merely appeared earlier but get no vote are slightly *better* under C (+0.0033 in total, SE 0.0004). So "worse on repeats" in [F027](../findings/F027.md) is more precisely "worse on targets the copy rule can supply". That fits training where the weights reduce credit exactly on vote-supported labels (`p/(p+u)` in [weighted.py](../../experiments/schedule/weighted.py)).

## Why the 5% rule caps C

On seen-vote targets, C's raw probability is much lower than A's. The median is 0.17 vs 0.40, and 12.0% vs 24.6% of these targets exceed 0.9. Under a 5% rule the copy term can contribute at most 0.05·q, a floor of about 3 nats even for a unanimous vote.

C falls into the copy-dominated regime (0.05q > 0.95p) on 12,658 targets, against 6,547 for A. Those targets account for −0.0174 of the −0.0253. Another 3,325 targets with near-unanimous votes (q ≥ 0.75), where A has p > 0.5 and C has p < 0.05, cost −0.0114 by themselves. Typical cases from the text (⟦ ⟧ marks the target):

- `M. inclinata . M. inclin⟦ata⟧`: q = 1, A 0.64 nats, C 2.33
- `north of St. Ign⟦ace⟧`: q = 1, A 0.56, C 2.38
- `Rhino … Rood⟦e⟧`: q = 1, A 0.61, C 2.36

The largest single losses are word pieces voted by one-token matches. Examples are `defeated the native T⟦ik⟧` (Tikal) and `main event , W⟦ald⟧`, with A around 0.1–0.5 nats and C around 3.6–4.3.

By suffix length, the seen-vote loss is −0.0102, −0.0071, −0.0039 and −0.0040 for lengths 1 to 4. The joint gate's mean copy mass is about 13% at length 1 and 31% at length 4 ([EV026](../evidence/EV026.md)). The frozen teacher gate's masses were not reported. C was trained with mean weight 0.41 on copyable labels ([E025 summary](../../results/E025.json)), which depends on both teacher odds and student confidence. The 5% rule is likely well below what C learned to rely on.

## Where the absent gain sits

C's absent savings per [local-novelty](local-novelty.md) segment:

- **CUT** (seen earlier in the article but cut off by the row reset)
  - CUT-near +0.0038, CUT-far +0.0072. Together that is about half of the +0.0222.
- **NEW** (first time in the article)
  - fragment +0.0048
  - initial-lower +0.0040
  - initial-cap +0.0008
  - top100 +0.0008
  - variant +0.0004
  - nonword +0.0002

Every segment is positive and many SEs from zero. C is better on 57% of absent targets, with a median gain of 0.066 nats. So the gain is broad, not carried by a few tokens. Half of it, though, falls on tokens that are "new" only because of the row reset. Large wins look like completing rare names or words from a prefix, such as `Born to Boog⟦ie⟧` (A 9.4 nats, C 0.2) and `B⟦illy⟧`. Large failures are the reverse, such as `Linc⟦ang⟧` (A 5.9, C 12.9).

## Heterogeneity and outliers

- **By article:** C wins 37 of 60 articles and 292 of 525 rows. Per-byte saving is negatively correlated with an article's share of seen-vote targets (r = −0.57). The worst articles are name-heavy and repetitive: *Tikal* (−0.0011), *Randy Blythe manslaughter case* (−0.0010), *Shikamaru Nara*. The best is *Military history of Australia* (+0.0012).
- **Dropping one article:** the total ranges from −0.0011 to +0.0013, with jackknife SE 0.0025. The sign of the tie is not determined.
- **Outliers:** they do not drive the tie. The 1% most C-favoured and 1% most A-favoured targets contribute +0.0104 and −0.0103 and nearly cancel. Trimming the extreme 0.1% at each end flips the total to −0.0001. Each side is broad and systematic, and their difference is noise-sized.

## Interpretation limits shared with the qualitative chapters

This section was added after a cross-review of [copy panel](copy-panel.md), [copy errors](copy-errors.md), [first-mention errors](first-mention-errors.md), [training passages](training-passages.md) and [local novelty](local-novelty.md). The same inline CPU checks on the same two loss arrays were used.

- **Unit.** Every stratum above is token-level and is weighted by BPB over bytes. The seen-vote cost is concentrated in short pieces:
  - 1–2-byte targets: −0.71 nats per token (n = 17,000)
  - 3–5 bytes: −0.33 (n = 19,463)
  - 6 or more bytes: −0.15 (n = 3,925)

  The absent gain also leans toward short pieces, at +0.18, +0.11 and +0.10 nats per token. Statements about *words* in the other chapters rest on different word segmentations, so they cannot be read off these token strata.
- **Position.** C's per-token effects are roughly stable across the row:
  - absent: +0.10, +0.12 and +0.12 nats for t < 64, 64–255 and ≥ 256
  - seen-vote: −0.67, −0.51 and −0.44
  - seen, no vote: +0.02 to +0.03

  The BPB totals grow toward the end of the row mainly because counts grow there. So against A, the tie is not driven by early-row artifacts. This does not address the position confound for C versus D raised in [training passages](training-passages.md). A has uniform weights, so it is not the control for that confound.
- **What "seen-vote" means here.** It is the E019 rule's support at evaluation time, which is the same rule that set the training weights. A deficit on this stratum is therefore close to what the weighting directly targets. It cannot discriminate between "lost in-context copying" and "parametric under-learning of copyable labels" without D or a mechanism probe.

## Caveats

- **No forecast, and one seed.** These strata and thresholds were chosen after seeing C's losses. Seed 42 has no saved per-target C losses, so nothing here is replicated. A42 and A43 under the same rule differ by 0.0156 BPB in total. The jackknife ignores training noise, which is probably larger than the 0.0002 tie.
- **B per-target losses are unavailable.** Saying the B gap sits on seen-vote targets is an inference. It comes from B's seen/absent totals ([EV026](../evidence/EV026.md): +0.0108 seen, +0.0154 absent vs A fixed) and from B fixed trailing C fixed. It is not a per-position comparison. B's decoder was co-trained with its own gate, so "B's decoder under 5%" is itself a mismatched readout.
- **No identity/mass split.** Saved losses are total-vocabulary NLL, so the absent rows mix identity with mass. C's mass also improved, by about 0.003 on seed 42 ([EV029](../evidence/EV029.md)).
- **The readout check this points to is not done here.** It would score C with the teacher gate's own g, computing −log((1−g)e^{−nll_C} + g·q) from the saved losses. That needs a gate pass over A43's validation hidden states, which is inference.
- **A fair comparison of copy strength needs care.** Any copy weight other than 5% would have to be chosen on training data or by cross-fitting. Choosing it on these 525 rows would be validation tuning.

## Seed 42: C′ from E026 versus A42 (exploratory)

Added 28 December 2026 while [E026](../experiments/E026.md) was still running. This section is exploratory and retrospective. It is not a test of E026's frozen criteria, and its other arm was not opened. The analysis ran inline on CPU only, with no fitting, no test data and no files written.

Inputs:
- [C′ plain losses](../../results/E026-C.npy), SHA-256 `6df50d20…f27e6974`
- [A42, A43, the suffix cache](../../results/E019.npz) and [C43](../../results/E025-C.npy)
- the C summary in [E026.json](../../results/E026.json)

Every model is scored with the same exact E019 5% rule as above. Recomputed fixed scores:

| Model | Fixed BPB |
|---|---:|
| A42 | 1.295778 |
| C′ | 1.308019 (matches E026.json) |
| A43 | 1.311414 |
| C43 | 1.311233 |

C′ also reproduces seed 42 C from E024 closely: plain 1.349854 vs 1.348897, identity 0.805979 vs 0.805842 ([E024](../../results/E024.json)). So the noise between two runs of the same seed is small next to the effects below.

### The shortfall is mostly a better A, not a worse C

On seed 42, C′ trails A42 under the fixed rule by 0.01224 BPB. On seed 43 the same comparison was a tie (+0.00018). The change from one seed to the other is −0.01242 (article jackknife SE 0.0011). It splits into two parts:

- **A side:** A42 is 0.01564 better than A43 under the same readout.
- **C side:** C′ is only 0.00321 better than C43.

About three quarters of the change between seeds therefore comes from the baseline. Raw scores across seeds were already 1.312699, 1.330483 and 1.323595 for seeds 42, 43 and 44 ([understanding](../understanding.md)), which makes A43 the weakest of the three. The seed 43 tie was against an unusually weak baseline.

| Stratum (C saving vs A, BPB) | Seed 42 | Seed 43 | Change (SE) | A42 vs A43 | C′ vs C43 |
|---|---:|---:|---:|---:|---:|
| Seen, vote for target | −0.02730 | −0.02528 | −0.00202 (0.00041) | +0.00274 | +0.00072 |
| Seen, no vote | +0.00053 | +0.00331 | −0.00277 (0.00047) | +0.00464 | +0.00187 |
| Absent | +0.01452 | +0.02215 | −0.00763 (0.00066) | +0.00826 | +0.00063 |
| **All** | **−0.01224** | **+0.00018** | **−0.01242 (0.00106)** | **+0.01564** | **+0.00321** |

The pattern within each seed is the same on both: a large loss on vote-supported targets, small changes on seen targets without a vote, and a gain on absent targets. Per token, C's seen-vote deficit is +0.51 nats on seed 42 and +0.47 on seed 43. The main thing that differs is the absent gain, at −0.078 vs −0.119 nats per token. That matches the conditional identity summaries:
- C is nearly seed-invariant, at 0.805979 vs 0.807310.
- A moves by 0.0081, at 0.817471 vs 0.825598 ([E023](../../results/E023.json), [EV030](../evidence/EV030.md)).

A42 already captures part of what C gains on absent tokens, so less is left for C to win.

By [local-novelty](local-novelty.md) segment, the absent part of the change is spread out:
- CUT-far −0.0026
- NEW-fragment −0.0020
- CUT-near −0.0014
- NEW-initial-lower −0.0008
- each remaining segment −0.0003 or less

In every segment, A42's improvement over A43 is close to the full change, and C′ vs C43 sits near zero.

### Not driven by a few passages

- C′ beats A42 in 14 of 60 articles, against 37 for C43. Article-level C − A agrees strongly across seeds (r = 0.78).
- The change is negative in 56 of 60 articles.
- The per-byte change has a median of −0.012 and a 10th–90th percentile range of −0.027 to −0.001. It is unrelated to article size (r = 0.04).
- The ten worst articles account for 45% of the change, with *Military history of Australia* (46 rows) the largest at −0.0011. That reflects their size more than unusual behaviour. Dropping any one article keeps the change within −0.0128 to −0.0121.
- Trimming the extreme 1% of targets at each end leaves −0.0115.

### Examples

These are seeded draws with `default_rng(20261228)` and are anecdotes. They show absent targets where A42 beats A43 by more than 2 nats while C′ and C43 agree within 0.5 nats. There are 811 such targets, worth +0.0028 BPB, against 531 in the reverse direction, worth +0.0018. Losses are fixed-rule nats, listed as A43 → A42 and C43 → C′.

- `a defeat to Old⟦ham⟧` (NEW-fragment): A 3.98 → 1.98, C 2.64 → 2.21
- `the Classic period of M⟦es⟧` (Mesoamerica, CUT-far): A 5.15 → 2.67, C 2.33 → 2.33
- `often ted⟦ious⟧` (NEW-fragment): A 2.91 → 0.34, C 0.32 → 0.08

In these cases A42 reaches about the level C already had on both seeds.

Vote-supported losses look the same on both seeds. For example, `Headlam … remained at Penfu⟦i⟧` (q = 1) has A42 0.11 and C′ 2.87, against A43 0.08 and C43 2.59. Similarly, `fire⟦arm⟧` has A42 0.11 and C′ 2.22.

### Reading

- **Pattern within a seed:** C's qualitative profile replicates on both seeds. C loses where the suffix rule can copy the target and gains on locally absent tokens.
- **Why the fixed-copying result differs:** C is roughly constant across these two seeds, while the plain baseline varies a lot. A42 is better spread across every stratum and article, especially on absent tokens.
- **So "fixed C recovers A" depends on the seed.** It reflects where the baseline lands, not something specific to C.

Limits:
- These are two seeds, sharing data order and validation.
- The decomposition by stratum and segment is post hoc.
- The jackknife omits training noise, beyond the one within-seed reproduction checked here.
- Saved losses cannot split absent loss into identity and mass, except through the aggregate identity scores cited above.

# How do C and A43 differ on words that repeat within a row?

**Exploratory, retrospective and descriptive analysis, 28 December 2026.** No forecast was recorded with `predict`. This chapter is not a finding and must not be read as a test of [E025](../experiments/E025.md). It describes associations and supports no causal claim. The main analysis uses seed 43. A separate seed 42 replication follows below. It used the CPU only: no training, inference, test data, temporary files or fitting on validation. The D arm was not opened for the main analysis, and no E026 R output was inspected.

Inputs:
- [C per-target losses](../../results/E025-C.npy) (SHA-256 prefix `be1d19d53dc4`)
- [A43 raw losses and the E019 suffix cache](../../results/E019.npz), key `"43"`
- `.runs/E005/validation.rows` and `tokenizer.json`
- for the replication: [C′ per-target losses](../../results/E026-C.npy) (SHA-256 prefix `6df50d20e31b`) and A42 (`results/E019.npz`, key `"42"`)
- the first 52,016 rows of `.runs/E005/train.rows`, the rows E025 trained on (see [training passages](training-passages.md))

**Reproduction.** [word_repeats.py](../../experiments/schedule/word_repeats.py) recomputes the paired table and the category counts, with raw and fixed losses. It asserts the values below for C and A43 and reads D only with `--with-d`. It reproduces C at 1.354206 raw and 1.311233 fixed BPB, and A43 at 1.330483 and 1.311414. The sensitivity checks were run inline with the same functions.

Related: [copy panel](copy-panel.md) (token-level C versus A43) · [matched readouts](matched-readouts.md) · [local novelty](local-novelty.md) · [F026](../findings/F026.md) · [F027](../findings/F027.md) · [F028](../findings/F028.md) · [E026](../experiments/E026.md) · [EV029](../evidence/EV029.md).

## Short answer

- **Within a row, C's loss on the rest of a repeated word does not fall on average, while A43's does.** There are 4,366 (row, word) groups whose first mention in the row is new to the visible history. C's mean per-piece continuation loss is 2.58 nats at that first mention and 2.57 at later mentions. A43 falls from 2.70 to 0.94. This holds for 2-, 3- and 4+-piece words and in every training-frequency bin.
- **A simple name-memorization account does not predict this pattern.** That account says C lost because down-weighting kept rare names out of its weights. Three observations sit poorly with it, though none rules it out:
  - At the first mention in the row, C matches or beats A43 in 6 of 8 frequency and case bins.
  - The repeat gap also appears for common lowercase words.
  - The gap persists for words whose lowercased form never appears as a whole word in training.
- **What remains open.** The gap may reflect weaker use of the earlier mention, but these data cannot establish a mechanism. C's later mentions are worse than its first in 48.8% of groups, so there is no evidence of anti-copying.
- **Seed 42 shows the same qualitative pattern** (C′ against A42, exploratory). C′ goes from 2.57 to 2.56 per piece, while A42 falls from 2.64 to 0.78. Two things change across initializations: first-mention parity weakens to 4 of 8 bins, and which words show a small C-side repeat benefit only partly overlaps.

## Procedure

- **Words.** A word starts at an alphabetic token that begins with `Ġ` or follows a non-alphabetic token. It continues through directly following alphabetic tokens without `Ġ`. "Multi-piece" means at least two pieces, every piece scored and no history reset inside the word.
- **Continuation loss.** The loss on pieces 2 to n, given the gold first piece, which is teacher-forced. It is reported as a sum per word or as a mean per piece. The first piece itself is excluded.
- **"First mention" means first in the row's visible history,** which starts at the row boundary or after a special token. About half of locally absent tokens occur earlier in the article ([local novelty](local-novelty.md)), so many "first mentions" are not first in the article.
- **Repeat categories.** A repeat is the same exact piece tuple seen earlier in the history.
  - R-same: the single preceding token matches that of an earlier mention.
  - R-changed: it does not.

  One token is a crude proxy for context. Longer contexts were not tested.
- **Training frequency.** Exact piece tuples, so case and leading space count, in the 52,016 rows. This gives 266,475 distinct multi-piece words. As a sensitivity check, a "variant" count lowercases, strips spaces and pools every segmentation and single-piece form of a whole word.
- **Case.** "Cap" means the first piece is uppercase. This includes sentence-initial words.
- **Uncertainty.** Row bootstrap: 1000 resamples with `np.random.default_rng(20261228)`, recomputing the pooled mean.
- **Greedy proxy.** Every continuation piece has p > 0.5. That is sufficient but not necessary for greedy completion from the gold onset. No argmax was saved and free generation was not measured.

## Denominators and categories

Of the 268,800 scored targets, 36,580 multi-piece words qualify, with 58,558 continuation pieces. Values are the mean continuation loss per word, summed over pieces, in nats.

| Category | Words | A43 | C | C − A43 (95% CI) | C worse | Greedy proxy A43 / C |
|---|---:|---:|---:|---:|---:|---:|
| R-same | 3,041 | 1.225 | 4.744 | +3.52 [+3.26, +3.77] | 91.8% | 62.7% / 22.6% |
| R-changed | 5,354 | 1.310 | 4.973 | +3.66 [+3.46, +3.88] | 90.0% | 64.1% / 22.2% |
| N-seenpieces | 498 | 3.884 | 4.564 | +0.68 [+0.43, +0.93] | 54.6% | 25.3% / 21.1% |
| N-somepieces | 5,422 | 5.588 | 5.350 | −0.24 [−0.29, −0.19] | 40.8% | 23.8% / 24.8% |
| N-unseen | 22,265 | 3.900 | 3.610 | −0.29 [−0.31, −0.27] | 39.3% | 26.5% / 28.8% |

N-seenpieces means the word is new but all its pieces were seen. N-somepieces and N-unseen mean some or none of its continuation pieces were seen.

R-same and R-changed do not differ much for C, so a one-token context match is not associated with smaller gaps. The gap appears on the first continuation piece (C 3.04 versus A43 0.87 per piece, n = 8,395) and on later pieces (2.69 versus 0.59, n = 5,774). The first piece of the word shifts less: for R-same, A43 5.66 versus C 6.37.

**Votes support repeats by design.** In the paired groups, 99.4% of the 14,169 continuation pieces at later mentions have a positive suffix vote (q > 0), and 91.0% have q = 1. At first mentions it is 2.9% of 7,201. So the repeat category is close to the label set that C's training down-weighted ([training passages](training-passages.md)). The fixed readout necessarily helps there.

## Paired first versus later mentions

Unit: a (row, word) group whose first mention in the row is new to the history and which recurs. Values are continuation loss summed per word, first → mean of later mentions, as C / A43. Exact-tuple frequency bins.

| Train freq | Case | Groups | First C / A43 | Later C / A43 | Later worse by >1 nat, C / A43 |
|---|---|---:|---|---|---:|
| 0 | lower | 49 | 14.76 / 14.12 | 14.53 / 9.79 | 14.3% / 0.0% |
| 0 | Cap | 188 | 14.90 / 14.99 | 15.08 / 4.48 | 21.8% / 1.6% |
| 1–9 | lower | 90 | 9.96 / 10.28 | 9.86 / 5.81 | 16.7% / 3.3% |
| 1–9 | Cap | 342 | 13.01 / 12.74 | 13.21 / 3.33 | 22.8% / 0.6% |
| 10–99 | lower | 426 | 3.84 / 4.07 | 3.80 / 2.17 | 14.6% / 3.3% |
| 10–99 | Cap | 970 | 6.28 / 6.79 | 6.31 / 1.44 | 14.2% / 0.8% |
| ≥100 | lower | 1,220 | 1.10 / 1.18 | 1.05 / 0.66 | 7.7% / 4.4% |
| ≥100 | Cap | 1,081 | 2.13 / 2.39 | 2.07 / 0.52 | 7.1% / 1.1% |
| all | | 4,366 | 4.637 / 4.840 | 4.628 / 1.531 | 11.7% / 2.2% |

With the fixed E019 readout, the per-word means for all groups are C 4.580 → 2.734 and A43 4.832 → 1.137. These come from the script's JSON output.

## Sensitivity: pieces and variants

Longer words have more pieces, so sums per word overweight them. Mean continuation loss per piece, first → later:

| Pieces | Groups | C raw | A43 raw | C fixed | A43 fixed | C later > first |
|---|---:|---|---|---|---|---:|
| 2 | 2,383 | 2.25 → 2.22 | 2.34 → 1.00 | 2.25 → 1.40 | 2.34 → 0.75 | 47.9% |
| 3 | 1,351 | 2.79 → 2.78 | 2.95 → 0.87 | 2.78 → 1.67 | 2.95 → 0.65 | 48.8% |
| 4+ | 632 | 3.39 → 3.42 | 3.53 → 0.91 | 3.31 → 1.90 | 3.51 → 0.65 | 52.1% |
| all | 4,366 | 2.58 → 2.57 | 2.70 → 0.94 | 2.57 → 1.56 | 2.70 → 0.71 | 48.8% |

The same pattern holds within lowercase and Cap at each length. For example, lowercase 2-piece words: C 1.53 → 1.49, A43 1.57 → 1.01, n = 1,225.

An exact piece tuple absent from training does not rule out memorization of variants, such as a different case, a missing leading space or a different segmentation. Of the 237 groups with exact frequency 0, 213 also have variant frequency 0. Among those, C goes from 6.15 to 6.19 per piece and A43 from 6.07 to 2.45. Lowercase groups with variant frequency ≥100 (1,272) give C 1.01 → 0.97 and A43 1.07 → 0.63. This narrows the variant objection. Substrings, hyphenated forms and morphology were not checked.

## Observations a name-memorization account does not predict

1. **First mentions are not where C trails.** C matches or beats A43 in 6 of 8 bins. The exceptions are exact-frequency-0 lowercase and 1–9 Cap words, with differences under 0.7 nats. Many of these "first" mentions may follow earlier article mentions outside the row.
2. **Common lowercase repeats also show the gap.** Exact frequency ≥100: 1,844 repeat occurrences, C 1.06 versus A43 0.63 per word, C worse at 74.0%. In 53 of them, C's loss rises by more than 1 nat from the first mention in the row while A43's falls. Seeded examples, as C / A43:
   - row 321, " rugby": 0.87 / 1.24 → 2.58 / 0.08
   - row 420, " grazing": 1.86 / 0.88 → 3.31 / 0.06
   - row 442, " weekend": 0.59 / 0.32 → 1.91 / 0.22. The preceding token matches here, but the wider context differs.

   With 53 of 1,844, these are a small tail, consistent with noise around an average of no change.
3. **The gap persists where whole-word memorization is least likely,** for words with variant frequency 0. The greedy proxy completes none of the 1,266 repeats of exact-frequency ≤9 words for C, against about a quarter for A43.

These observations fit reduced use of earlier mentions in the passage better than missing stored knowledge, matching the token-level "Beckham" case in [copy panel](copy-panel.md). Interpreting them otherwise is possible: repeats occur later in the row, and C's training changed weights on exactly these vote-supported labels. They therefore refine [F027](../findings/F027.md) descriptively but do not establish a mechanism.

## Counterexamples and new words

- **C beats A43 by more than 1 nat at 78 of 8,395 repeats.** These are mostly frequent words where A43 itself is poor, such as row 518, " Guinea" after "New": C 0.07 / A43 4.89.
- **C beats A43 by more than 1 nat on 3,864 N-unseen words,** for example " Thorvald" after "won by Lord": C 5.89 / A43 11.29. This is the word-level face of the absent-target gain in [F026](../findings/F026.md) and [F027](../findings/F027.md).
- **N-seenpieces (498 words).** A43 is lower than C for rare new words built from pieces seen earlier. For exact frequency 0: 12.36 versus 14.66 lowercase, and 7.93 versus 10.76 Cap. The gap vanishes at frequency ≥100 (C − A43 −0.08 [−0.21, +0.05]). The small counts warrant only a tentative note.

## Exploratory replication on seed 42 (C′ versus A42)

C′ is the E026 reproduction of seed 42 E024 C. A42 is the seed 42 raw cooldown model. Both use the same 525 validation rows and the same training rows as seed 43. Definitions, groups and caveats are unchanged, so the word groups and denominators are identical: 36,580 words and 4,366 paired groups. The analysis was run inline with the `word_repeats.py` helpers. No D or R output was used. It recomputes C′ at 1.349854 raw and 1.308019 fixed BPB, and A42 at 1.312706 and 1.295778.

| | Seed 42: C′ / A42 | Seed 43: C / A43 |
|---|---|---|
| R-same, C − A per word (95% CI) | +3.74 [+3.47, +4.00] | +3.52 [+3.26, +3.77] |
| R-changed | +3.84 [+3.63, +4.03] | +3.66 [+3.46, +3.88] |
| N-seenpieces | +0.96 [+0.69, +1.25] | +0.68 [+0.43, +0.93] |
| N-other | −0.15 [−0.17, −0.14] | −0.28 (pooled) |
| Paired per word, first → later | C′ 4.61 → 4.59, A42 4.72 → 1.26 | C 4.64 → 4.63, A43 4.84 → 1.53 |
| Per piece, all groups | C′ 2.57 → 2.56, A42 2.64 → 0.78 | C 2.58 → 2.57, A43 2.70 → 0.94 |
| Per piece, 2 / 3 / 4+ pieces (C side) | 2.25 → 2.24 / 2.77 → 2.75 / 3.37 → 3.36 | 2.25 → 2.22 / 2.79 → 2.78 / 3.39 → 3.42 |
| Later mention worse than first (C / A) | 49.5% / 11.9% | 48.8% / 11.5% |
| Fixed readout per word, first → later | C′ 4.55 → 2.73, A42 4.71 → 0.96 | C 4.58 → 2.73, A43 4.83 → 1.14 |
| Variant frequency 0 (213 groups), per piece | C′ 6.12 → 6.14, A42 6.14 → 2.02 | C 6.15 → 6.19, A43 6.07 → 2.45 |
| Lowercase, exact frequency ≥100 (1,844 repeats) | C′ 1.01 vs A42 0.58, C′ worse 73.1% | C 1.06 vs A43 0.63, C worse 74.0% |
| Greedy proxy, repeats of words with exact frequency ≤9 (1,266) | C′ 0.0%, A42 33.4% | C 0.0%, A43 about 25% |

**What holds across initializations.** In every exact-frequency bin and at every word length, C′ shows no average fall from first to later mention, while A42 falls sharply. This includes the three seed 43 examples:
- " rugby": C′ 0.60 → 1.37, 2.19, 1.69, while A42 goes 1.15 → 0.03–0.05
- " grazing": C′ 1.86 → 2.44–4.66, while A42 goes 0.41 → 0.07–0.98
- " weekend": C′ mixed, 0.11–3.78

Among common lowercase repeats, C′ rises by more than 1 nat while A42 falls in 49 of 1,844, against 53 for seed 43.

**What changes.**
- **First-mention parity is weaker.** C′ matches or beats A42 in 4 of 8 bins, not 6. Every first-mention difference is under 0.4 nats. A42 is also stronger on repeats than A43 (later 1.26 versus 1.53), so seed 42's gaps are slightly larger. C′'s gain on other new words is smaller (−0.15 versus −0.28).
- **Small C-side repeat benefits are partly word-specific.** 191 groups show a C′ repeat benefit above 2 nats, against 170 for C. Only 95 groups are in both. For comparison, A42 has 2,121. The per-group repeat benefit correlates 0.71 between C′ and C, and 0.94 between A42 and A43.
- **Concrete exceptions, seeded draws:**
  - row 432, " Asahi": C′ 15.99 → 13.18, while C goes 14.55 → 16.55
  - row 314, " Sweet": C′ 4.10 → 1.71, C 3.78 → 2.00
  - row 384, " enantiomeric": C′ 25.69 → 21.22, level with A42's 21.14

  Even here, C′ mostly stays above A42.
- **Counterexamples.** C′ beats A42 by more than 1 nat at 64 of 8,395 repeats, against 78 for seed 43.

Both seeds share the validation rows, the training rows and the teacher design. This is a replication across initializations only, not an independent sample.

## Limitations

- **Two initializations, shared validation and training rows.** A43 and A42 are separate runs, not shuffled controls. [repeat control](repeat-control.md) reports a 0.0043 BPB D-versus-A difference at seed 42 as a noise scale.
- **Categories select on labels and position.** Repeats come later in the row, with more context. Selecting groups by recurrence can also induce regression toward the mean.
- **"First" is within the row only.** Context is tested with one preceding token. Cap is a rough proxy for names.
- **Teacher-forced losses only.** The greedy proxy is conservative.
- **Cuts were chosen after reading [copy panel](copy-panel.md).** These include case, bins and the 1-nat threshold. The examples are seeded draws, but they remain anecdotes.

## Next diagnostic

Record a forecast, then run `word_repeats.py --with-d`. If D's later mentions fall like A43's while C's do not, that associates the gap with targeted weighting rather than with seed or training noise. It would still be one seed.

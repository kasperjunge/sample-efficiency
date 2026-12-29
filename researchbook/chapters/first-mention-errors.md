# Where does C gain on words new to the article?

**Exploratory, retrospective analysis, 28 December 2026.** No forecast was recorded and this is not a test of [E025](../experiments/E025.md). It used the CPU only, with inline scripts and no temporary files. There was no training, no inference, no tuning and no test data, and the D arm was not opened.

Inputs:
- [C target losses](../../results/E025-C.npy) (SHA-256 prefix `be1d19d53dc4`, recomputed at 1.354206 BPB)
- [A43 and A42 raw losses](../../results/E019.npz) (A43 recomputed at 1.330483 BPB)
- the article reconstruction and segments from [article_novelty.py](../../experiments/schedule/article_novelty.py), defined in [local novelty](local-novelty.md)
- whole-word counts over the 52,016 training rows E025 used

Related: [matched readouts](matched-readouts.md) gives C's savings per segment. [Copy errors](copy-errors.md) covers repeats within a row. This chapter looks only inside the article-first segments, chiefly NEW-fragment (+0.0048 BPB) and NEW-initial-lower (+0.0040).

## Short answer

- **Fragments:** the gain comes from completing moderately rare words and names from their first piece. Predictable morphology contributes little.
- **Lowercase starts:** the gain is a small, broad improvement on common vocabulary. Genuinely novel words contribute almost nothing.
- **Article novelty does not set the size of C's gain.** Per target, C gains about as much on tokens absent only because of the row reset (+0.111 nats) as on article-first tokens (+0.129). The gain tracks being absent from the visible row, not being new to the text.

## Definitions

Each article-first target falls in exactly one subgroup:
- *Name-like* fragment: a later piece of a capitalized word that does not start a sentence. A word starts a sentence when the preceding non-space byte is `. ! ? " = :` or a newline, or there is none. This is a proxy and is not entity tagging.
- *Suffix* fragment: the final piece of a word, when that piece is in a fixed list (`s ed ing ly ion(s) ation(s) ity ment(s) ive ous ical ism ist ize/ise ...`).
- *Rare*: fewer than 100 whole-word occurrences in the E025 training rows. *Common*: 100 or more.

Savings are A43 − C in BPB over all 1,085,549 content bytes. "Per token" is the mean A43 − C in nats.

As a seed-noise control, the same table shows A42 − A43. A42 is a plain model that is 0.0178 BPB better overall. Bins use training frequency rather than either model's loss, which avoids regression to the mean.

| Group | Targets | C saves | C per token | A42 saves | A42 per token |
|---|---:|---:|---:|---:|---:|
| seen in row | 129,290 | −0.04588 | −0.267 | +0.00952 | +0.055 |
| reset-only (CUT) | 74,213 | +0.01098 | +0.111 | +0.00415 | +0.042 |
| article-first | 65,297 | +0.01117 | +0.129 | +0.00411 | +0.047 |
| fragment, lowercase, rare | 4,996 | +0.00171 | +0.258 | +0.00097 | +0.145 |
| fragment, lowercase, common | 5,551 | +0.00063 | +0.086 | +0.00027 | +0.036 |
| fragment, name-like, rare | 3,555 | +0.00160 | +0.339 | +0.00064 | +0.136 |
| fragment, name-like, common | 1,693 | +0.00052 | +0.231 | +0.00025 | +0.109 |
| fragment, sentence-initial capital | 919 | +0.00038 | — | +0.00014 | — |
| onset, lowercase, common | 27,232 | +0.00384 | +0.106 | +0.00096 | +0.027 |
| onset, lowercase, rare | 3,086 | +0.00020 | +0.050 | +0.00009 | +0.023 |
| onset, capitalized | 7,255 | +0.00084 | +0.087 | +0.00033 | +0.034 |
| NEW-variant (case variant of an earlier word) | 2,761 | +0.00040 | +0.108 | +0.00013 | +0.034 |

Both large segments are broad:
- C beats A43 on 61.7% of fragments and 56.0% of lowercase onsets.
- The segment sums favor C in all 60 articles for both.
- The article jackknife SE is 0.0004 for fragments and 0.0003 for lowercase onsets.

## Fragments

- **Morphology is small.**
  - Suffix pieces total +0.00018 BPB on 841 targets. A43 already predicts them well, with a mean of 1.3–2.9 nats.
  - The list is narrow. Some inflections split unusually, such as `unaven⟦ged⟧` and `sp⟦anned⟧`, and fall under "final-other". That puts morphology somewhere between 0.0002 and the 0.0014 lowercase final-other total, and it cannot be isolated more precisely here.
- **Rare words gain most.**
  - Words with 10–99 training occurrences contribute +0.0024, half the fragment gain, at +0.30 nats per token.
  - Words absent from training contribute only +0.0003, on 1,175 targets.
  - The gain is in recalling spellings of words seen a few times in training. It is not in spelling unseen words.
- **Easy pieces show no gain.** Fragments A43 already predicts below 1 nat (5,870 targets) net to zero.
- **Name-like pieces** contribute +0.0021, the largest per-token gain. Examples include `Born to Boog⟦ie⟧`, `George Gersh⟦win⟧` and `In H⟦av⟧ana`.

## Lowercase starts

- 95% of the +0.0040 comes from words with 100 or more training occurrences, at about +0.1 nats per token. Single-token words give +0.0031 and first pieces of multi-piece words give +0.0010.
- Rare or novel lowercase words give only +0.0002 (+0.05 nats per token). Words with 1–9 training occurrences give zero.
- Capitalization and spacing variants are minor. NEW-variant contributes +0.0004, and only 73 article-first word onsets lack the leading space.
- Low-loss onsets (A43 below 1 nat) are slightly worse under C.

## Sample

The sample draws four targets with `random.Random(20261228).sample` from each subgroup, in this order:
1. lowercase suffix
2. lowercase interior
3. lowercase final-other
4. name-like interior
5. name-like final-other
6. single-token lowercase onset
7. multi-piece lowercase onset

It adds the two largest wins and two largest losses per subgroup. Values are A43 → C in nats.

- Typical targets are near ties: `profession⟦ally⟧` 0.0 → 0.0, `wild⟦f⟧ires` 3.1 → 3.0, `the oldest⟦ surviving⟧` 2.9 → 3.0, `his father⟦ found⟧` 6.7 → 6.5.
- Wins:
  - `big sage⟦br⟧ush` 6.8 → 0.4
  - `slipping unchallen⟦ged⟧` 6.0 → 0.1
  - `Motorsp⟦orts⟧ Park` 5.9 → 0.4
  - `larrikin⟦ism⟧` 8.2 → 3.0
  - `Frank Trigg⟦ providing⟧` 11.5 → 6.6
  - `in total⟦ mount⟧ing` 10.0 → 4.8

Counterexamples, which are large and not rare:
- `uncele⟦br⟧ated` 10.9 → 15.1
- `musicsc⟦ape⟧` 4.8 → 11.0
- `McCona⟦ug⟧hey` 5.0 → 10.1
- `the Pres⟦que⟧ Isle River` 1.3 → 5.4
- `ital⟦ics⟧` 3.3 → 6.6
- `Norway '⟦ kept⟧` 10.7 → 15.2
- `the 30⟦ week⟧ tour` 7.2 → 10.9

## Limits

- Saved target losses cannot separate absent mass from identity per subgroup. The E025 aggregates attribute most of C's absent gain to identity: C 0.8073 versus 0.8256 for the A43 decoder ([E025](../../results/E025.json), [E023](../../results/E023.json)).
- A42 shares the same qualitative profile, with larger gains on rare fragments than on common onsets. That shape is partly generic to a model that does better on these tokens. What is specific to C is the magnitude: 2–4 times A42's gain per token while C is much worse on seen targets. C is one seed against one baseline.
- Name-like is a capitalization proxy. "Rare" depends on a single 100-occurrence threshold.
- The A43-loss bins mentioned above select on A43's own noise. They describe the data but are not evidence of mechanism.

## Synthesis for Kasper

C's article-first gain is not mainly about new entities or new vocabulary. It has two parts:
1. A broad gain of about 0.1 nats on common words at high-entropy word onsets. The same per-token size appears on reset-only targets.
2. A larger per-token gain (about 0.3 nats) completing moderately rare training words and names once their first piece is given.

Morphology, case and spacing variants, and words unseen in training are each at most a few ten-thousandths of a BPB. The cost on seen targets is about four times the article-first gain.

The most useful next distinction is whether part 1 is a calibration shift toward tokens outside the row history. That can be tested with the stored E023-style mass and identity scores per subgroup, or with a fixed-temperature or history-penalty readout on A. Neither is attempted here. Nothing in this analysis bears on freed capacity or causal mechanism.

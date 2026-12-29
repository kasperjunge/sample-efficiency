# What does "locally absent" actually contain?

Exploratory analysis, 28 December 2026. Retrospective and descriptive. No forecast, no new training, no test data and no E025 output. Inputs were the 525 validation rows, the tokenizer, the validation parquet, training-row token counts and the [E019 cache and raw losses](../../results/E019.npz). [E023](../experiments/E023.md), [F026](../findings/F026.md) and [F027](../findings/F027.md) rest on this set. [E025](../experiments/E025.md) will be read against it.

## Short answer

About half of the 139,510 absent targets are not new to the article. They are absent only because each 512-token row resets history at its start. The remaining half are first occurrences in the article, and most of those look like real new words. Tokenizer artifacts and function words are a small slice. The row cutoff is the large artifact.

## Linking rows to articles

The bloodGPT preparation script (`trainer/prepare.py`) rebuilds each article as BOS, tokens and EOS. It cuts the stream into 513-token windows with stride 512, drops each article's tail and shuffles the rows with seed 17. Adjacent rows are therefore unrelated, and the shared boundary token is not enough to link them: each true link had 3.7 false candidates on average. Rebuilding the 60 articles from the local validation parquet gave the following checks:

- The 283,560 tokens match the manifest.
- All 525 rows match exactly one window, byte for byte.
- The seed 17 shuffle reproduces the stored row order exactly.
- All 465 consecutive pairs share their overlap token.

Only 60 rows start an article. The other 465 are continuations. Articles span 1 to 46 rows, with a median of 7. EOS never appears as a target, and 14,820 tail tokens were never scored.

## Segmentation

The segments below are mutually exclusive and assigned in order. Each is a deterministic function of row, position, the rebuilt article and the tokenizer. That lets them partition saved target losses without any stored conditional array. BPB uses the 1,085,549-byte content denominator and the raw E019 losses for A. The jackknife standard error is for the A43 − A42 difference with one article left out at a time.

| Segment | Rule | Targets | Share of absent | A42 BPB | Mean loss (nats) | Jackknife SE |
|---|---|---:|---:|---:|---:|---:|
| seen | In row history (complement of absent) | 129,290 | — | 0.4348 | 2.53 | 0.0006 |
| CUT-near | Earlier in the article, at most 512 tokens back | 29,757 | 21.3% | 0.1520 | 3.84 | 0.0002 |
| CUT-far | Earlier in the article, more than 512 back | 44,456 | 31.9% | 0.2725 | 4.61 | 0.0002 |
| NEW-top100 | First in article, train-frequency rank ≤100 | 5,145 | 3.7% | 0.0204 | 2.98 | 0.0001 |
| NEW-nonword | First in article, no letters (digits, punctuation, `@-@`) | 3,104 | 2.2% | 0.0216 | 5.24 | 0.0001 |
| NEW-variant | First token ID, but its whole word appeared earlier, ignoring case | 2,761 | 2.0% | 0.0202 | 5.51 | 0.0001 |
| NEW-fragment | Non-initial BPE piece of a word new to the article | 16,714 | 12.0% | 0.0617 | 2.78 | 0.0002 |
| NEW-initial-cap | Capitalized first piece of a new word | 7,255 | 5.2% | 0.0641 | 6.65 | 0.0001 |
| NEW-initial-lower | Lowercase first piece of a new word | 30,318 | 21.7% | 0.2654 | 6.59 | 0.0002 |

The two CUT segments together hold 74,213 targets, or 53.2%, and 0.4245 of A42's 0.8779 absent BPB. Of these, 22,158 are top-100 types such as ` the`, ` of`, ` .`, `s` and `ing`. A model with an article-length context could copy them. No model here sees across rows, so CUT measures parametric prediction of frequent and topical tokens. It does not measure novelty.

Early positions are a cross-cut rather than a separate segment. Positions below 32 hold 14,544 absent targets and 0.083 BPB. Their absent rate starts at 97% and falls to 46% beyond position 128, and most are CUT. Article-start rows hold only 15,391 absent targets, 664 of them in the first 16 positions, mainly title tokens.

## Examples

Here ⟦ ⟧ marks the target.

- CUT: a continuation row that opens mid-article and predicts ` the` or ` @-@`, both used many times in earlier rows.
- NEW-top100: the first ` was` or ` which` in an article, about once per article.
- NEW-nonword: `on January⟦ 2⟧ ,` and `5 @.@⟦ 7⟧ kg`.
- NEW-variant: `an open⟦ day⟧` after an earlier "Day", and `Rec⟦e⟧iving` after "receiving".
- NEW-fragment: `zoop⟦l⟧ankton`, `boycot⟦ted⟧` and `Colorado Tra⟦il⟧`. These pieces are cheap once the word has started.
- NEW-initial-cap: `Professor Scott⟦ Den⟧mark`, `Carter ,⟦ Ell⟧iott` and also `mid @-@⟦ September⟧`.
- NEW-initial-lower: `producing enzymes⟦ capable⟧ of` and `trained⟦ black⟧ soldiers`.

## Limits on identification

- Capitalization is a weak proxy for names. NEW-initial-cap also includes month names and sentence-initial words outside the top 100. No named-entity tagger was used, so "first appearance of a rare name" is bounded by this segment and is not identified.
- The rank-100 cutoff and the word definition (runs of letters, digits and UTF-8 bytes) are choices. Using rank ≤500 instead would reclassify about 6,200 more word-initial targets as common.
- NEW-variant uses a whole-word regex, so it only detects variants of whole words. Same-case reuse with a different segmentation was very rare, at 14 targets.
- Segments tell us where loss falls. They do not separate total absent mass from conditional identity. That split needs full logits, which saved target losses do not contain.
- The E023 sensitivity used contiguous 25-row blocks in shuffled order. Rows from one article fall into many blocks, so those blocks are not independent. An article-level jackknife over 60 clusters is the defensible version. The largest article holds 9.2% of absent targets.

## How to read E025

Apply the segment masks to each model's saved target losses and report paired differences with article-jackknife errors. Per-segment noise between the two raw seeds was 0.0001–0.0006 BPB, below the 0.001 threshold but not negligible for small segments.

An absent identity gain concentrated in CUT would mean better prediction of frequent and topical tokens beyond the row. A gain concentrated in NEW-initial would support identifying genuinely new words. A gain mainly in NEW-fragment or NEW-top100 would be a tokenization-level effect. The partition is exploratory, and its thresholds were chosen without looking at any E025 loss.

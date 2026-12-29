# What did the learner actually predict in E032–E036?

Retrospective review, 29 December 2026. All five outcomes were known before case selection. The original forecasts and findings stand. This review asks what kinds of predictions moved and what else could explain them. It does not evaluate lasting transfer.

## The decision

Match the frequency of the target token before measuring persistence. The [local effect in E036](../findings/F040.md) is real in the measured sample, but it is easy to misread. The learner often became slightly more confident about an article it already expected. We still need to distinguish reinforcement of an adjacent pair from a broader preference for a recently frequent token.

## Three predictions of the same word

In [E036](../experiments/E036.md), group 8 was closest to the median whole-passage contrast. A source about a macaw used “of the” when describing its skull. The same update changed three predictions in a passage about a historical site. The comparison source discussed bird parasites. Each percentage is the model's probability of the true next token, ` the`, including its leading space.

| Probe X, row 164552 | Offset | Before | Pair source | Other source |
|---|---:|---:|---:|---:|
| northern outlet of … | 6 | 25.93655% | 25.98451% | 25.95628% |
| bend of … | 31 | 28.96047% | 28.96444% | 28.95590% |
| under the control of … | 87 | 25.26027% | 25.24895% | 25.26047% |

At the first position, the leading alternatives were “Lake” (2.32%) and “B” (1.44%). The article was already the top choice at all three positions. The update helped twice and hurt once. A shared two-token ending does not determine the direction of change in every context.

A random counterexample is group 216, probe X, offset 61. After “cockpit of”, the target probability fell from 50.32384% to 50.30167% with the matching pair. It rose to 50.35653% with the other source. That other source used the target token ten times, versus twice in the matching source. In the same group's other probe, “and” was followed by “the”. The matched update raised its probability from 3.99882% to 4.00402%, while “that” remained the leading prediction at about 40.5%.

## How representative are those cases?

The [composition check](../../experiments/reviews/pair_contexts.py) covers all 690 E036 completion positions. There were 96 distinct pairs. Of the 690 endings, 518 were ` the` and 72 were ` a`. “Of the”, “in the” and “to the” in lowercase accounted for 171, 104 and 61 positions. In 674 positions both tokens began with a space. This is a tokenizer boundary heuristic, not a linguistic annotation.

In 122 of 256 groups, every completion was ` the`. For each of the two probes in those groups, compare the two source passages' counts of this exact token among their 128 targets. Average the completion gain within each probe before comparing sources. Positive means the source containing the pair helped more. Units are millionths of a nat per completion.

| Target count in the pair source | Probes | Positive contrasts | Mean advantage |
|---|---:|---:|---:|
| Fewer than the other source | 113 | 44 | −199.53 |
| Equal | 18 | 9 | +157.52 |
| More | 113 | 99 | +681.04 |

The two probes in a group are dependent. Every unequal group supplies one probe to each outer row, so a uniform shift in preference for “the” cancels in the group contrast. Frequency alone cannot be inferred to explain the result. Frequency interacting with context is plausible. The nine equal-count groups are too few to resolve that possibility. The 13 groups without any “the” completions were positive in 12 cases, a reason to test other endings deliberately. These are exploratory splits chosen after reading examples.

The strongest and weakest completion groups also show why whole-passage and local results need separate reporting. Group 208 improved “that he” but lost overall. Group 191 lost on “with the” in a football contract context but won overall. Neither extreme represents typical performance.

## What the earlier studies were picking up

### E032 · Related topics and word fragments

In [E032](../experiments/E032.md) group 183, the largest structural advantage, the source discussed Bosnia and Herzegovina and the matched passage discussed the Bosnian War. They were different reconstructed articles. At matched row 134541, offset 32, the visible stem was “Bosn”. The model put 90.04% on `ian`, 5.96% on `ians` and 3.22% on `ia`. The actual continuation in “Bosniaks” began with `i`. Its probability rose from 0.07357% to 0.07468%. A large relative gain on a rare fragment left the model strongly favoring a different ending. The pattern proxy also found topical overlap.

Random group 32 tells a different story. A source on natural history was matched to a passage containing a numerical range. The largest positive token change on that probe was a thousands-separator marker, `@,@`, from 8.0134% to 8.0359%. The model preferred “and”. A format prediction can contribute to the same score as an entity fragment.

### E033 · What shuffling destroyed

The [reordered probes](../experiments/E033.md) sometimes cut through words and punctuation. In random group 163, X offset 44, the target was a closing bracket after “wanted to do”. The top alternative was “so”. In group 60, the largest overall gain, one ordering spliced together cyclone fragments. Y offset 2 asked for “west” after “one toward the”. A weather source raised the probability from 0.04332% to 0.04396%, while the comparison gave 0.04326%. The model still preferred “film”. Exact token-count balance came at a cost to the interpretability of these contexts.

### E034 · Relative advantage can mean less damage

In [E034](../experiments/E034.md) random group 125, Y offset 2, the target after “the two” was “stars” in a binary system. The model preferred the hyphen marker. The weather source reduced the target probability from 0.20188% to 0.20162%. The other source reduced it further to 0.20006%. This was the largest favorable contrast in that probe, even though neither update improved the prediction.

Group 44, the largest overall gain, paired a baseball season recap with a passage about the Asian Games. Both contained section headings and sports language. At Y offset 20, “Games” rose from 0.13536% to 0.13680%, while “War” remained the top choice. Matching uncommon token IDs did not rule out related topics.

### E035 · A letter-based selection rule can move punctuation

In [E035](../experiments/E035.md) median group 20, X offset 16, the true token after “counter” was `@-@` in “counter-attacking”. Its probability moved from 27.51592% to 27.54688% with the aligned update and 27.48220% with the other update. The leading prediction was the fragment `p` at 35.21%. This was the largest aligned advantage on X, even though selection favored letter patterns.

In random group 57 the aligned source helped predict “and” after “farmed continuously” but hurt “Europe” after “across”. The signs differed within one probe. The group lost overall. It would be easy to tell the opposite story by choosing only the conjunction.

## Sampling, reconstruction and limitations

The [journal](../journal/J002.md) records the sampling decision. Group and offset indices are zero-based. Offset t predicts token t+1. X and Y are the two probes in trace order. E032 instead has one update and five probes. Its primary contrast compares the pattern probe with its control. For E033–E036 the paired contrast averages AX minus AY and BY minus BX. Case selection used the saved scores.

| Study | Three random groups | Nearest median | Highest | Lowest |
|---|---|---:|---:|---:|
| E032 | 68, 32, 86 | 57 | 183 | 182 |
| E033 | 163, 176, 10 | 2 | 60 | 137 |
| E034 | 13, 102, 125 | 19 | 44 | 78 |
| E035 | 57, 123, 17 | 20 | 93 | 175 |
| E036 | 29, 225, 216 | 8 | 197 | 223 |

The [panel code](../../experiments/reviews/E032_E036.py) uses NumPy seed 37000 plus the study number, samples without replacement, and adds E036 completion extremes 208 and 191. It reconstructs the original training windows and permutations, then replays 58 independent normalized steps across 32 groups from the E005 prefix. No new model was saved. No validation or test rows were read. The earlier [validation review](repeat-examples.md) also found that the same target can have very different local support. It is context for this interpretation, not a replication.

For each probe inspect the largest positive and negative token change or paired difference, plus every E036 completion. These deliberately selected positions illustrate mechanisms. They cannot estimate how often a model changes its mind. Across the 186 selected positions, the leading decoded prediction stayed the same after the aligned update. Small changes in probability can still matter for compression.

The traces contain aggregate losses. The probabilities above come from replay on MPS. An initial tolerance of 1e-8 for update gains failed on a 2.61e-8 discrepancy. The repeated check used 1e-6 for paired gains and 2e-6 for E032 absolute means. Maximum discrepancies were 2.05e-7 and 6.11e-7 nats per target respectively. E033, E035 and E036 matched their saved mean changes exactly. Original per-token logits were unavailable for comparison.

From the project root, with the original training rows, tokenizer, E005 prefix and local traces restored, run the following. The panel contains decoded corpus text and stays local.

```sh
mkdir -p results/qualitative
uv run --locked python -m experiments.reviews.E032_E036 > results/qualitative/replay.jsonl
uv run --locked python -m experiments.reviews.pair_contexts
```

The retained E005 prefix at `.runs/E005/prefix.safetensors` is 320,980,104 bytes with SHA-256 `526e2f1f39c017fbc8d8b636ff365476f1e286f6c6c9fc4cbf8b1886db768716`. Keep it while these replay checks and matched follow-ups depend on it. Review for release once the direction closes and a verified reconstruction or archive is available. The other historical checkpoints remain unchanged pending a dependency review.

## Next discriminating comparison

Use intact probes and match the exact target and predecessor frequencies between both sources. Vary adjacency. Compare repeated-pair endings against other occurrences of the same target in the same probe. Keep a separate panel without “the” or “a”. A general token-frequency boost should also help unmatched occurrences. A pair-specific effect should concentrate after the matched predecessor. Check feasibility and preregister before scoring. No new experiment was launched.

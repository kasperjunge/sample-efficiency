# Why might fixed copying rescue targeted weighting?

Exploratory analysis, 28 December 2026. Written while [E025](../experiments/E025.md) was still training. No E025 losses were inspected before the panel was fixed. A final audit against the E019 rows and cache, before D was opened, confirmed every snippet, target and cache value below and reproduced the random draws. This is a qualitative panel, not a prospective forecast recorded with `predict`. Use it to interpret E025, never as evidence for or against it. [Fixed copying](../findings/F022.md) · [Targeted weighting](../findings/F027.md) · [Training question](../questions/Q008.md) · [Strategy](../reflections/R008.md)

## The mechanism under examination

In seed 42, C put weight 0.42 on training labels that had a positive copy vote, against 0.91 for the shuffled control D, and lost 0.051 BPB on seen tokens ([EV029](../evidence/EV029.md)). The E019 suffix rule mixes 5% copy probability q into the next-token distribution whenever a suffix of length k ≥ 1 matches ([EV024](../evidence/EV024.md)). Hypothesis H: C learned less on targets the suffix rule can copy and more on the rest, so attaching the fixed rule recovers more for C than for D. E025 saves only per-position target losses. It saves no greedy predictions, ranks or full distributions, so every statement here concerns the loss on the actual target.

H predicts:

- Where q = 1, C raw is worse than D raw, and C gains more from fixed copying than D does.
- Where q = 0 or k = 0, C raw is no worse than D raw.
- Where both models already assign p > 0.9, C and D are about equal.

## Indexing and exact checks

`results/E025-{C,D}.npy` will be (525, 512) arrays of loss in nats. Entry `[i, t]` scores the target `rows[i, t+1]`, where `rows` is `.runs/E005/validation.rows` read as `<u2` and reshaped to (525, 513). In the `cache` array of `results/E019.npz`, column 0 is the history length n, column 1 the suffix length k, column 2 the recency mass r (r = 0 means the target is absent) and column 4 the suffix probability q. Fixed loss is `-log(0.95·exp(-nll) + 0.05·q)` when k > 0 and the raw loss otherwise. Token 8189 appears only at column 0, in 60 rows. Rows are separate windows, not a continuous stream, so a row without 8189 starts in the middle of an article with no history.

These identities follow from the rule itself, so failures indicate misaligned arrays rather than a refuted hypothesis:

1. Where k = 0, fixed equals raw exactly for both C and D.
2. Where k > 0 and q = 0, fixed minus raw is exactly 0.051293 nats for both. So C fixed − D fixed equals C raw − D raw.
3. Where q > 0, the fixed rule changes by less than one unit per unit of log p. So C fixed − D fixed keeps the sign of C raw − D raw with a smaller magnitude.

## Panel

Each entry gives (row, t), a decoded excerpt and target, then the cache state, then E011 seed-43 raw → fixed loss in nats (A, not an E025 score), then the prediction.

**Ambiguous function word.** Suffix length 1–2 and 0 < q ≤ 0.5.

- (234, 434) "…Jean Dubulle of" → " the". k = 1, q = 0.222. Earlier successors of " of": the ×2, several, Lady, Mus, govern, San, many, sevent. A 1.432 → 1.435. Prediction: |C − D| raw < 0.15. Fixed changes each model by under 0.05 and helps only if that model's p < 0.222.
- (520, 465) "…and attended performances" → " of". k = 1, q = 0.25. Successors: of, -, suffered, across. A 2.702 → 2.574. Prediction: fixed helps both by 0.1–0.2. C − D keeps its raw sign, shrunk.

**Unique proper name.** q = 1.

- (433, 291) "…during The Joshua Tree" → " Tour". k = 4, two earlier matches, the latest 166 tokens back. A 1.373 → 1.235. Prediction: C raw > D raw. C's fixed gain exceeds D's.
- (317, 382) "…The Tikal National" → " Park". k = 4, one match 377 back. A 0.572 → 0.534. Prediction: same direction, |C − D| raw < 0.3.

**Continuation inside a multi-token word.** k = 4 and q = 1.

- (37, 314) "Kokush" → "o". Match 58 back. A 0.106 → 0.100. Prediction: C ≈ D within 0.05, raw and fixed. Fixed gain under 0.01.
- (200, 463) "visit to Ethiop" → "ia". Match 297 back. A 0.015 → 0.015. Prediction as above. C raw − D raw > 0.2 here would show that targeted weighting harms even trivial copies.

**Misleading repeated template.** k ≥ 3, q = 0, target visible elsewhere.

- (343, 220) "…Kentucky House of Representatives" → " .". k = 4. The earlier occurrence continued " at". A 0.577 → 0.628. Prediction: C raw ≤ D raw. Fixed adds exactly 0.0513 to both.
- (504, 296) "…of Dali = = =" → " \n". k = 3. The earlier match continued " M". A 0.000 → 0.051. Prediction: both near zero raw and 0.051 fixed. This is the clearest example of the pure 5% penalty.

**Long range.** k ≥ 2, q = 1, latest match more than 300 tokens back.

- (246, 468) "…the General Ass" → "embly". k = 3, 429 back. A 0.031 → 0.029. Prediction: C ≈ D, both confident.
- (6, 397) '…performed " Where the St' → "re" (from "Streets"). k = 4, 333 back. A 3.664 → 2.599. Key item. Prediction: C raw > D raw, C's fixed gain ≥ D's, both gains above 0.5 nats. C raw < D raw here and on the proper names would weaken H.

**Window boundary.** A row that starts mid-article, an early position, and an absent name that recurs at least three times later in the row.

- (71, 10) "…who had organized northern" → " Bur" (Burma). k = 0, absent. A 7.001 → 7.001. Prediction: fixed equals raw. C raw ≤ D raw slightly. This measures only the decoder, because copying cannot help.

**Article start after token 8189.** Row 11 begins "= J. C. W. Beckham =".

- (11, 8) "= J. C. W. B" → "eck". k = 0, n = 8, absent. A 4.751 → 4.751. Prediction: fixed equals raw. C ≤ D.
- (11, 23) "…Wickliffe B" → "eck". k = 1, q = 1, copying the title, 15 tokens back. A 0.345 → 0.325. Prediction: C raw ≥ D raw with a small gap after fixed. Later repeats at t = 87, 239, 247, 267, 319 and 428 (all k ≥ 1, q = 1) should behave alike.

**No suffix match.** k = 0 with the target visible.

- (115, 373) '…" \n During' → " the". A 0.512 → 0.512. Prediction: fixed equals raw. C raw ≤ D raw.

## Aggregate version

Single positions are noisy. The category means are the stronger test. H predicts:

- Mean C raw − D raw is positive over the proper-name, multi-token and long-range masks.
- It is negative over the misleading-template and no-match masks, and over absent targets with k ≥ 3 and q = 0 (4342 positions).
- On q = 1 positions, mean raw − fixed is larger for C than for D.

Mask sizes are 4526 function words, 1164 proper names, 2210 multi-token, 4985 misleading templates, 1062 long range, 238 window boundaries and 53,711 no-match positions.

## Selection method

Every mask requires target < 8189 and is defined on the validation tokens and E019 cache alone:

- **Function word:** target in {Ġthe, Ġof, Ġand, Ġa, Ġin, Ġto, Ġwas, Ġ,, Ġ., Ġis, Ġfor, Ġon, Ġby, Ġwith, Ġas, Ġthat, Ġat, Ġhis, Ġfrom}, 1 ≤ k ≤ 2, 0 < q ≤ 0.5.
- **Proper name:** token matches `Ġ[A-Z][a-z]{2,}`, k ≥ 2, q = 1.
- **Multi-token:** token matches `[a-z]+`, k = 4, q = 1.
- **Misleading template:** k ≥ 3, q = 0, r > 0.
- **Long range:** k ≥ 2, q = 1, n > 300, latest match more than 300 tokens back, recomputed with E019's suffix matcher.
- **Window boundary:** row not starting with 8189, t ≤ 24, proper-name regex, r = 0, at least three later copies in the row.
- **No match:** k = 0, r > 0.

Take the masks in that order and apply `np.argwhere` in row-major order. Draw three from each with `rng.choice(len(idx), 3, replace=False)`, using one shared `np.random.default_rng(2025)`. The panel uses draws 1–2 for function words and proper names, draws 1 and 3 for multi-token, misleading template and long range, draw 2 for the window boundary and draw 1 for no match. The final audit reproduced all 21 draws and every mask size. Targets were decoded with the ByteLevel tokenizer and checked in context, for example "St|re|ets", "Ethiop|ia" and "B|eck|ham". Their byte widths match E019.

## Limitations

- The window boundary's first draw, (84, 22) → " The", was rejected because the regex treats a sentence-initial word as a name.
- Draw 2 was set aside for multi-token, (228, 414) → "oc", for misleading template, (478, 388) → " to", and for long range, (217, 466) → " of". This choice was discretionary, made after the E011 losses had been seen, and is not part of the rule. These three can serve as supplementary positions.
- The row 11 items were chosen by hand from the first row that starts with an article.
- E011 seed-43 losses were visible for the three draws per category before the panel was settled. This is mild contamination, although they are not E025 scores.
- The categories are regex heuristics.
- Validation rows are shared and exploratory. E025 is one seed, and training used E022 gate values rather than the constant 0.05.
- Agreement with H would not prove that reduced weight on copyable targets causes the whole effect.

## Outcomes

D outcomes to be added after D completes. The C-versus-D predictions above remain untested.

## Exploratory results: C versus the original seed-43 model

Added after C finished, while D was still training. The panel and its predictions were fixed before any E025 losses were opened. The predictions concern C versus D, so comparing C with the original model A (E011 raw, from `results/E019.npz`) is a related but different comparison. Losses are in nats. Fixed means the E019 5% suffix rule. Sources are `results/E025-C.npy` and the C summary in `results/E025.json`. Everything was computed on CPU.

**Exact checks passed.** Where k = 0, fixed equals raw (maximum difference 0). Where k > 0 and q = 0, the shift is 0.051293 to within 1e-15. Across all 40,388 positions with q > 0, fixed shrinks C − A without changing its sign, with no violations. C reproduces the summary's 1.354206 raw and 1.311233 fixed BPB. A scores 1.330483 raw and 1.311414 fixed.

| (row, t) | target | k, q | A raw → fixed | C raw → fixed | C − A raw / fixed |
|---|---|---|---:|---:|---:|
| (234, 434) | " the" | 1, 0.22 | 1.432 → 1.435 | 1.681 → 1.671 | +0.249 / +0.236 |
| (520, 465) | " of" | 1, 0.25 | 2.702 → 2.574 | 2.188 → 2.128 | −0.514 / −0.446 |
| (433, 291) | " Tour" | 4, 1 | 1.373 → 1.235 | 3.301 → 2.465 | +1.929 / +1.230 |
| (317, 382) | " Park" | 4, 1 | 0.572 → 0.534 | 0.699 → 0.650 | +0.127 / +0.116 |
| (37, 314) | "o" | 4, 1 | 0.106 → 0.100 | 4.676 → 2.833 | +4.570 / +2.732 |
| (200, 463) | "ia" | 4, 1 | 0.015 → 0.015 | 0.246 → 0.233 | +0.231 / +0.218 |
| (343, 220) | " ." | 4, 0 | 0.577 → 0.628 | 0.782 → 0.833 | +0.205 / +0.205 |
| (504, 296) | " \n" | 3, 0 | 0.000 → 0.051 | 0.000 → 0.052 | 0.000 / 0.000 |
| (246, 468) | "embly" | 3, 1 | 0.031 → 0.029 | 0.039 → 0.037 | +0.008 / +0.008 |
| (6, 397) | "re" | 4, 1 | 3.664 → 2.599 | 4.844 → 2.856 | +1.180 / +0.257 |
| (71, 10) | " Bur" | 0, absent | 7.001 → 7.001 | 7.950 → 7.950 | +0.948 / +0.948 |
| (11, 8) | "eck" | 0, absent | 4.751 → 4.751 | 4.005 → 4.005 | −0.746 / −0.746 |
| (11, 23) | "eck" | 1, 1 | 0.345 → 0.325 | 4.133 → 2.730 | +3.788 / +2.405 |
| (115, 373) | " the" | 0, seen | 0.512 → 0.512 | 0.526 → 0.526 | +0.014 / +0.014 |

C has higher loss than A on all seven panel positions with q = 1, and fixed copying lowers C's loss more on each. H predicts this direction for C versus D. A is not a stand-in for D, so this does not test H.

**Surprising failure: high loss on rare continuations within the passage.** The panel expected confident word continuations to stay near A's level. Instead, C's loss is 4.570 nats higher on "Kokush|o" and 3.788 higher on the first body mention of "B|eck". "Ethiop|ia" (+0.231) and "General Ass|embly" (+0.008) stay close. One untested explanation is that those words are common enough to predict without the passage.

**Beckham.** C has lower loss than A on the heading's "eck" (4.005 versus 4.751) but much higher loss on its repeats:

| Position (row 11) | t = 23 | 87 | 239 | 247 | 267 | 319 | 428 | 469 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C raw | 4.13 | 4.69 | 4.73 | 5.12 | 4.59 | 4.53 | 4.01 | 4.52 |
| A raw | 0.35 | 0.21 | 0.21 | 0.14 | 0.07 | 0.10 | 0.29 | 0.33 |

Every later mention has q = 1, except t = 469 with q = 0.889. C fixed sits at 2.70–2.91 because the 5% mixture caps the loss near −log 0.05 ≈ 3.0. A fixed stays below 0.33.

**Aggregate by copy state.** Denominator: all 268,800 scored positions. Contributions are normalized by 1,085,549 content bytes.

| Class | Positions | Mean C − A raw / fixed | Contribution to C − A in BPB, raw / fixed |
|---|---:|---:|---:|
| Absent (r = 0) | 139,510 | −0.119 / −0.119 | −0.02215 / −0.02215 |
| Seen, k = 0 | 53,711 | −0.039 / −0.039 | −0.00281 / −0.00281 |
| Seen, k > 0, q = 0 | 35,191 | −0.011 / −0.011 | −0.00049 / −0.00049 |
| 0 < q < 1 | 15,712 | +0.259 / +0.139 | +0.00541 / +0.00290 |
| q = 1 | 24,676 | +1.335 / +0.682 | +0.04377 / +0.02238 |

On average, C's loss is lower than A's in the classes where the suffix rule cannot place the label and higher where it can. Fixed copying roughly halves the copyable loss, which is just enough to bring C fixed level with A fixed (−0.00018 BPB). Among q = 1 targets, the loss is concentrated in word-internal lowercase pieces: 13,832 positions, mean C 2.659 versus A 0.658, with C worse at 88.7% of them.

**First versus later mentions.** Unit: a (row, token type) pair occurring at least twice in its row, whose first occurrence is absent from history. There are 41,283 such pairs covering 127,110 later positions. For each pair, the later losses are averaged first.

| Subset | Pairs | First mention C / A | Later mean C / A | Mean drop C / A | Share of pairs worse on repeats C / A |
|---|---:|---:|---:|---:|---:|
| All | 41,283 | 3.867 / 3.966 | 3.705 / 3.401 | 0.163 / 0.565 | 47.3% / 39.5% |
| Word-internal pieces | 9,929 | 2.558 / 2.747 | 2.493 / 1.417 | 0.065 / 1.330 | 49.4% / 25.9% |
| Capitalized tokens | 3,769 | 5.665 / 5.703 | 5.527 / 5.328 | 0.138 / 0.376 | 47.1% / 40.9% |

The Beckham pattern also appears in aggregate. C's loss is no higher than A's on first mentions, but for word-internal pieces it barely improves on repeats while A improves by 1.33 nats. Fixed later means are 1.782 for C and 1.257 for A.

**Label selection biases.** All these classes are defined using the target: absence, q, recurrence within the row and regex type. They describe where the change occurs and cannot be used to make predictions. The pairs depend on future labels and select recurring, topical tokens. A row that starts mid-article can make a first mention look absent when it is not. Later mentions come at larger t, with more context. Pair weighting differs from position weighting. The regex classes are heuristic.

**Interpretation.** Within this single seed, C's lower loss falls on targets the suffix rule cannot place and its higher loss on targets it can, especially repeated word pieces. The 5% fixed rule offsets this only partly. These are group differences in target loss. They do not show what C learned, or that the weighting caused the pattern, without the D control and further seeds. This differs from the plain seen-token cost described in [F027](../findings/F027.md). Whether the shuffled control D shares any of this pattern remains open until D finishes.


## Paired panel outcomes after D finished

Exploratory losses in nats on the original positions. Lower is better. Each row scores the actual next token with the true prefix supplied.

| Row | Position | C | D | C fixed | D fixed |
|---|---|---|---|---|---|
| 234 | 434 | 1.6808 | 1.7402 | 1.6712 | 1.7270 |
| 520 | 465 | 2.1877 | 1.7969 | 2.1281 | 1.7719 |
| 433 | 291 | 3.3014 | 2.7171 | 2.4652 | 2.1825 |
| 317 | 382 | 0.6989 | 0.6976 | 0.6496 | 0.6484 |
| 37 | 314 | 4.6758 | 0.0954 | 2.8327 | 0.0904 |
| 200 | 463 | 0.2465 | 0.3384 | 0.2326 | 0.3185 |
| 343 | 220 | 0.7818 | 1.3243 | 0.8331 | 1.3755 |
| 504 | 296 | 0.0004 | 0.0003 | 0.0517 | 0.0516 |
| 246 | 468 | 0.0392 | 0.0206 | 0.0372 | 0.0195 |
| 6 | 397 | 4.8442 | 0.7348 | 2.8563 | 0.6820 |
| 71 | 10 | 7.9499 | 7.9657 | 7.9499 | 7.9657 |
| 11 | 8 | 4.0046 | 4.7495 | 4.0046 | 4.7495 |
| 11 | 23 | 4.1329 | 0.1331 | 2.7298 | 0.1260 |
| 115 | 373 | 0.5259 | 0.6803 | 0.5259 | 0.6803 |

# What do the copyable training labels actually look like?

Exploratory, qualitative and descriptive analysis, 28 December 2026. Retrospective. Not a forecast recorded with `predict` and not a finding. CPU only, one niced process, no training, GPU, network or test data. Inputs: the first 52,016 rows of `.runs/E005/train.rows` (the rows behind [E005](../experiments/E005.md), [E024](../experiments/E024.md) and [E025](../experiments/E025.md)), `.runs/E005/tokenizer.json`, `.runs/E005/validation.rows` and the E019 validation cache. Related: [E019 suffix rule](../experiments/E019.md) · [F027](../findings/F027.md) · [EV029](../evidence/EV029.md) · [Q008](../questions/Q008.md) · [local novelty](local-novelty.md) · [copy panel](copy-panel.md).

**Contamination note.** No E025 result file was opened. While reading the book I did read [copy panel](copy-panel.md), whose last section reports exploratory E025 C-versus-A aggregates. The hypotheses below were written after that reading, so they are not blind to C. They concern C versus D, and D's per-target losses were not seen.

## Short answer

- **Eligibility reproduces exactly.** A CPU port of the E019/E022 suffix vote marks 4,006,445 of the 26,632,192 training targets (15.043617%) as eligible for down-weighting (q > 0). That equals the `copyable` value 0.15043617138236312 in `results/E024.json` digit for digit.
- **The fully copyable labels (q = 1) are mostly the second and later pieces of words.** Of the 2,476,325 q = 1 labels, 39.3% are later pieces of capitalized words (the "ann|eman" of a repeated "Hanneman") and 21.0% are later pieces of lowercase words. Ordinary grammar is a minority of q = 1. It dominates the partial votes instead: function words are 33.0% of the 1,530,120 labels with 0 < q < 1, mostly through one-token matches with split votes.
- **The copyable share depends strongly on position.** It rises from 5.0% at positions 0–63 to 20.4% at 448–511, and the later half of each row holds 63.0% of eligible labels. D's permutation within each batch spreads the removed weight evenly across positions. C versus D therefore changes where in a row the weight is removed, as well as which labels lose it.
- **Being eligible is not the same as being down-weighted.** The weight is w = p/(p + u). It falls far below 1 only where the student's probability p is small compared with u = q·g/(1−g). Eligible grammar labels the student already predicts well keep w near 1. The per-token weights were streamed and discarded. Only E024's aggregate means (seed 42) are known. Every class table below describes eligibility, not weight.
- **Locally absent does not mean name, and it does not mean new.** Names (my rough heuristic for name-like tokens) make up only 22.6% of absent training targets. Lowercase content words are 36.3% and function words 13.4%. 88.3% of training rows start mid-article and every article tail is dropped, so "absent" in training means absent from the 512-token window, as [local novelty](local-novelty.md) found for validation.

## How the numbers were computed

Rows are 513 tokens. Target t is `row[t+1]`, predicted from `row[≤t]`. Batch s holds rows 16(s−1) to 16s−1 in file order (`weighted.cpp`). The rows come from `prepare.py`: each article is encoded as 8189 + tokens + 8190, cut into windows of 513 with stride 512 (the tail is dropped) and shuffled with `random.Random(123)`.

The suffix vote follows `features()` in `experiments/schedule/gate.cpp`. History resets at row start and after token ≥ 8189. The match length k is the longest visible ending of length 1–4 with an observed successor. q is the share of matching positions whose successor equals the target. "Seen" means the target occurs in the visible history, as in E023. The [appendix](#appendix-reproduction) gives the code.

Exact checks:

1. On all 525 validation rows, the reconstructed k, q and seen equal `results/E019.npz` `cache[:,:,1]`, `cache[:,:,4]` and `cache[:,:,2] > 0` exactly (maximum q difference 0.0). The E019 cache was built by `copy_screen.py`, not by the C++ code. Equivalence with `gate.cpp` rests on reading the code and on check 2.
2. On the training rows, eligibility (q > 0) gives 0.15043617138236312, identical to E024's `copyable = (u > 0).mean()`.
3. Every eligible label is a seen label, and no eligible label is a special token.

Runtime was 31 s on one core under `nice -n 19`.

## Eligibility and observed weights

The weight formula is from `weighted.py` and E024. Teacher odds are u = q·exp(z), where z is the frozen E022 nonlinear gate logit on E005 hidden states, so exp(z) = g/(1−g). C uses the detached w = p/(p+u), with p the evolving student's target probability. D receives C's weights permuted within each 8192-target batch.

- **q = 0 (22,625,747 targets): w = 1 exactly in C.** The driver asserts this.
- **q > 0 (4,006,445 targets): 0 < w ≤ 1/(1+u).** w is small only when p ≪ u. Illustration with a made-up gate value of g = 0.5 (actual g values are not available): " the" with p = 0.6 and q = 0.14 keeps w ≈ 0.81, while a new name piece with p = 0.01 and q = 1 gets w ≈ 0.01.
- **Observed, seed 42 only ([EV029](../evidence/EV029.md)):** C's mean weight is 0.423557 on eligible labels and 1 elsewhere. Overall it is 0.913282 = 1 − 0.150436 × 0.576443, which checks. D's mean is 0.912445 on eligible labels and 0.913430 elsewhere.
- **Unavailable:** weights per token, per class, per position or per step. Only `weights_sha256` survives, and the log has no weight columns. So it is unknown how the 0.42 mean divides between names and grammar, or how it changed as p grew during training. In this chapter, "copyable" always means eligible.

## Denominators for the training rows

All 52,016 rows are included (3,251 steps × 16). There are 26,632,192 targets: 26,632,182 content targets and 10 EOS targets. 6,063 positions follow BOS at t = 0 and are always inactive.

| Copy state | Targets | Share |
|---|---:|---:|
| Inactive (k = 0) | 13,836,869 | 51.96% |
| Active, q = 0 | 8,788,878 | 33.00% |
| 0 < q < 1 | 1,530,120 | 5.75% |
| q = 1 | 2,476,325 | 9.30% |
| Eligible (q > 0) | 4,006,445 | 15.04% |
| Seen / absent content | 12,826,677 / 13,805,505 | 48.2% / 51.8% |

31.2% of seen targets are eligible. Among eligible labels, k = 1, 2, 3, 4 account for 2,184,312, 882,732, 443,525 and 495,876. **54.5% of eligible labels rest on a single-token match.** The eligible rate among active positions rises with k: 25.5%, 37.3%, 49.0%, 52.4%.

### By token class

The classes are deterministic rules on the target token and its predecessors, defined in the appendix. They are heuristics. "Name-like" means a capitalized word start that does not follow a sentence boundary (cap_mid), or a later piece of a word whose first piece is capitalized (cont_cap). Titles, months and capitals after a quotation mark fall into cap_mid as well.

| Class | Targets | Eligible rate | q = 1 rate | Absent rate | Share of eligible | Mean q if eligible | k ≥ 2 share of eligible |
|---|---:|---:|---:|---:|---:|---:|---:|
| layout (` \n`, ` =`) | 491,037 | 45.4% | 10.6% | 18.1% | 5.6% | 0.52 | 34.9% |
| wikiat (`@-@` etc.) | 233,106 | 17.5% | 14.8% | 28.5% | 1.0% | 0.92 | 48.3% |
| punct | 2,716,390 | 13.0% | 7.3% | 15.3% | 8.8% | 0.72 | 50.0% |
| number | 757,758 | 11.9% | 6.6% | 70.2% | 2.3% | 0.71 | 48.0% |
| function word | 6,378,790 | 12.2% | 4.3% | 29.1% | 19.4% | 0.55 | 22.1% |
| cap_initial (after ` .`, ` \n`, ` =` …) | 771,132 | 20.3% | 2.3% | 60.4% | 3.9% | 0.34 | 12.1% |
| cap_mid | 2,561,346 | 13.7% | 7.7% | 58.6% | 8.8% | 0.68 | 51.1% |
| low_word | 6,496,710 | 5.5% | 2.5% | 77.1% | 9.0% | 0.61 | 45.0% |
| cont_cap | 2,938,388 | 35.6% | 33.1% | 55.0% | 26.1% | 0.97 | 64.8% |
| cont_low | 3,287,525 | 18.6% | 15.8% | 68.7% | 15.3% | 0.93 | 48.4% |

The two broad groups contribute about equally to eligibility, but differently:

- **Name-like** (cap_mid and cont_cap, 5,499,734 targets): 1,398,174 eligible (34.9% of all eligible). 83.6% of these have q = 1, mean q is 0.90 and only 38.7% rest on k = 1. A later piece of a capitalized word is eligible in 62.9% of k = 1 positions and in 93.6–97.6% of k ≥ 2 positions.
- **Grammar** (layout, wikiat, punct and function, 9,819,323 targets): 1,391,253 eligible (34.7%). Only 40.0% have q = 1, mean q is 0.60 and 68.0% rest on k = 1. 6,004,021 grammar targets are seen but not eligible, against 983,929 for name-like.

Composition of each copy state:

- **q = 1:** cont_cap 39.3%, cont_low 21.0%, function 11.0%, punct 8.0%, cap_mid 7.9%, low_word 6.6%, other 6.2%.
- **0 < q < 1:** function 33.0%, low_word 12.7%, layout 11.2%, cap_mid 10.2%, punct 10.0%, cap_initial 9.1%, other 13.8%.
- **Absent:** low_word 36.3%, cont_low 16.4%, function 13.4%, cont_cap 11.7%, cap_mid 10.9%, number 3.9%, other 7.5%.

## What the text looks like

Every example comes from a seeded draw: `np.random.default_rng(20261228)`, four draws per category in row-major `argwhere` order. `…context → [target]` is decoded text.

**Repeated names: copy works where grammar cannot.** These make up the bulk of q = 1.

- row 31883 (step 1993) t = 257, k = 2: "…The bombardment severely wounded Piz" → ["anth"]
- row 44620 (step 2789) t = 441, k = 3: "…Kuisma left the team , and Gesch" → ["w"]
- row 51418 (step 3214) t = 391, k = 4: "…home runs hit while the Bridegro" → ["oms"]

A whole sampled row (row 12954, step 810, about the band Slayer) shows the pattern. `[[x]]` marks q = 1, `[x]` marks 0 < q < 1 and `{x}` marks an absent name-like label:

> … by{ H}{ann}{eman} prior to his passing . Ar{aya} has explained that H[[ann]][[eman]] had two songs … which Ar[[aya]] said that[ he] and H[[ann]][[eman]][ had] been working on … " P{ian}{o}{ W}{ire} " , an unfinished track that[ H][[ann]][[eman]][[ had]][ been][[ working]][[ on]] …

The first "Hanneman" is absent and has to be predicted from parameters alone. Every later mention after "H" is q = 1. These are exactly the labels where p is low and u is high, so C would give them the smallest weights. Note that the initial piece "H" receives only a split vote, and the label carrying the most information, the first piece of a new name, is never eligible.

**Predictable grammar that becomes eligible by accident.**

- **Split vote after a one-token match.** row 24558 t = 482, k = 1, n = 7, q = 0.14: "…cabinet appointees had been members of" → [" the"]. row 49421 t = 451, k = 1, n = 18, q = 0.06: "…struck on the chin ," → [" and"]. Here q is small and the student's p is probably high, so the weight is likely close to 1.
- **A repeated phrase makes grammar fully copyable.** row 13082 t = 501, k = 4, q = 1: "…the song was released as a download" → [" on"]. row 44391 t = 143, k = 4: "…to recruit monsters . Players" → [" can"].
- **Sentence-initial capitals.** These are eligible 20.3% of the time with mean q 0.34, because ` .` matches every earlier sentence end and its successors split the vote. Being eligible says little here.

**Names that cannot be copied.**

- **Absent, despite possibly appearing earlier in the article** (1,500,283 cap_mid and 1,617,348 cont_cap targets). row 24317 t = 136: "…moved to New Hamp" → ["shire"]. row 17922 t = 53: "…, Räikkönen , and Kub" → ["ica"]. Both rows start mid-article.
- **Seen, but the suffix points elsewhere** (709,014 cap_mid targets). row 22361 t = 346: "…readings . Leonard Hug supported" → [" W"]. row 47727 t = 116, k = 2, q = 0: "…his sons Ali Tabar and Wala" → [" J"]. Initials and single-letter pieces are visible in the history but follow other contexts.
- **Eligible with a misleading majority** (126,412 cap/cont labels with q ≤ 0.34). row 4608 t = 477, k = 1, n = 9, q = 0.11: "…all of their lands in" → [" Norm"].

**Grammar that cannot be copied.** There are 567,516 absent function words at t ≥ 256, for example row 51666: "…rusticated stone arch . All the" → [" other"] and row 49204: "…However , there was" → [" an"]. Absent is not the same as unpredictable.

**Formatting and tables.**

- **Heading markup.** row 19039 t = 18, k = 2, q = 1: ". \n = = History = = \n =" → [" ="]. Heading closers and ` \n` reach a 45% eligible rate, with split votes.
- **WikiText number formatting.** row 25085: "…between 130 @,@ 000 and 20 @,@" → [" 000"]. Eligible `@-@`-family labels have mean q 0.92.
- **Lists and timetables.** The most copyable row, row 19240 at 73.1% eligible, is a train timetable: "Bondi Junction , all stations to Central , Redfern , Sydenham , Wolli Creek , …" repeated with small changes. Next is row 49528 at 68.9%: "…6 @.@ 9 inches ( 175 mm ) long …" repeated per reservoir. The least copyable rows, about 3%, are narrative prose.

## Possible confounds for our aims

1. **Position.** For positions 0–63, 64–127, …, 448–511, the eligible rate is 5.0, 10.3, 13.5, 15.7, 17.3, 18.6, 19.6 and 20.4%. The absent rate is 79.1, 60.7, 53.6, 49.3, 46.2, 43.8, 41.9 and 40.3%. In C, about 63% of the removed weight falls on the later half, if weight is unrelated to position given eligibility. That cannot be checked without per-token weights. In D, the expected weight is 0.913 at every position. **A C-versus-D difference can therefore come from changing where in the row weight is removed, not only from which labels lose it.** Two controls would separate these: permuting within position buckets, or permuting only among eligible labels.
2. **Rows and articles.** First windows are 6,063 rows (11.66%). They have a higher eligible rate (16.97% against 14.79%) and a similar absent rate (49.9% against 52.1%). Only 10 rows contain EOS, because tails are dropped. Absence is therefore partly an artifact of the window boundary, as in [local novelty](local-novelty.md). An absent label is not necessarily new to the article.
3. **Concentration in a few rows is mild.** The eligible share per row has percentiles min 2.9%, p10 9.8%, median 14.3%, p90 21.3%, p99 30.3% and max 73.1%. The top 10% of rows hold 16.8% of eligible labels and the top 1% hold 2.4%. Eligible labels per batch range from 940 to 1758 of 8192 (median 1224). D moves weight between rows within a batch, but list-heavy rows are too rare to dominate.
4. **Order and time.** The eligible rate is 15.0431% in steps 1–2601 and 15.0456% in the cooldown steps 2602–3251, so eligibility does not change with time. The weights do. Since w depends on the evolving p, a label that becomes easy to predict regains weight as training proceeds. C and D share the same multiset per batch, so they share this time profile. Neither is a constant-weight control, and the profile was not recorded.
5. **Formatting inflates eligibility.** Layout, wikiat and punct make up 15.4% of eligible labels. Much of this is WikiText markup. The weight probably removes little from them where p is high, but they inflate counts of "copyable" labels and any analysis by class.
6. **The name heuristic is noisy.** cap_mid includes song titles ("When the Stillness Comes"), months and pronouns after a quotation mark. cont_cap can also capture ordinary sentence-initial words. These are proxies for capitalization, not verified names.

## Hypotheses for checking E025 on validation

These are proposed checks for the central review, not frozen forecasts. Unit: per-target raw losses (nats) of plain C and plain D on all 268,800 validation positions, if E025 saved them. Interval: 95% bootstrap over the 525 rows, 2000 resamples with `np.random.default_rng(20261228)`, recomputing pooled per-target means. Every mask is defined by the reconstruction above, which equals the E019 cache.

Validation denominators. 268,800 content targets: 129,290 seen and 139,510 absent. There are 24,676 q = 1, 15,712 with 0 < q < 1 and 88,902 seen with q = 0, so the eligible rate is 15.03%, the same as in training. By half (t < 256 / t ≥ 256): q = 1 10,049 / 14,627, 0 < q < 1 4,869 / 10,843, seen q = 0 37,871 / 51,031, absent 81,611 / 57,899. Among q = 1: name-like 12,295, of which cont_cap 10,085, and grammar 5,713.

- **H-learnability (C vs D, q = 1 only).** w falls only where p ≪ u, and repeated name pieces dominate q = 1 in training. So the mean C − D raw loss on name-like q = 1 targets (12,295) should exceed that on grammar q = 1 targets (5,713) by more than 0.10 nats, with a bootstrap interval for the difference above zero. **Falsified** if the interval includes zero or the sign reverses. That would mean C's penalty on copyable labels does not track how hard the label is to predict without copying. Then the damage looks generic, for example a weaker general copying circuit, rather than targeted at labels with small p.
- **H-position (C vs D, absent and seen q = 0).** If F027's absent-identity gain comes from which labels lose weight (selectivity) rather than from where in the row weight is removed, then within each of the two strata, C − D in the later half minus C − D in the earlier half should be under 0.05 nats in absolute value. **Falsified for selectivity** if |late − early| ≥ 0.05 nats with a bootstrap interval excluding zero in either stratum. Position would then be entangled with the treatment, and a control that permutes within position buckets would be needed before attributing F027 to selectivity.

Neither check can establish mediation. Both are one seed on shared validation rows.

## Implications for research

- **The q = 1 set is mostly repeated words, of which repeated names are the largest part.** That is the kind of label generally thought to train in-context copying, though it was not tested here. Removing its gradient is a direct way to trade copying for parametric prediction. Graded designs could raise that weight late in training, shield k ≥ 2 repeats of word pieces, or down-weight only labels where the copy rule beats the student by a margin.
- **Single-token matches make up over half of the eligible labels, mostly grammar with split votes.** A rule that requires k ≥ 2 would cut eligibility by 54.5% and remove mostly grammar. Since w is already near 1 where p is high, it is unclear how much this would change the weights actually applied.
- **D controls for the weight multiset, not for position.** A position-matched permutation, a permutation only among eligible labels and a constant weight on eligible labels would separate the effects of position, of p-dependence and of eligibility alone.
- **Saving a compact weight trace would turn eligibility into observed weight** for future runs: the mean weight by class and by step, a few KB.

## Limitations

- One training stream and one seed's aggregate weights. Seed 43 weights are unknown here.
- The classes are heuristics applied to the target and its predecessors, so they describe where weight can go, not causes.
- Using row-major `argwhere` and four draws per category for the examples is arbitrary. Individual examples are anecdotes.
- Article linkage for training rows was not rebuilt. The cut-artifact share comes from validation ([local novelty](local-novelty.md)).
- The hypotheses were formed after reading C-versus-A results in [copy panel](copy-panel.md).

## Appendix: reproduction

Run from the sample-efficiency root with `PYTHONDONTWRITEBYTECODE=1 nice -n 19 ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python` (numpy 2.5.5, tokenizers 0.22.2). The scripts lived in `/tmp` and are not part of the book. The core follows.

```python
def feats(x):  # x: 513 ints. Port of gate.cpp features()
    k, n, q, seen = [0]*512, [0]*512, [0.0]*512, [False]*512
    start, occ, vis = 0, {}, set()
    for t in range(512):
        a = x[t]
        if a >= 8189: start, occ, vis = t + 1, {}, set(); continue
        best, pos = 0, []
        for i in occ.get(a, ()):          # earlier i with x[i] == x[t], successor j = i+1
            j, kk = i + 1, 1
            while kk < 4 and j - kk > start and x[j-1-kk] == x[t-kk]: kk += 1
            if kk > best: best, pos = kk, [j]
            elif kk == best: pos.append(j)
        occ.setdefault(a, []).append(t); vis.add(a)
        y = x[t+1]; seen[t] = y in vis
        if pos: k[t], n[t], q[t] = best, len(pos), sum(x[j] == y for j in pos) / len(pos)
    return k, n, q, seen
```

Classes from `s = tok.decode([y])`, checked in order:

1. `special` if y ≥ 8189.
2. `layout` if s is ` \n` or strips to `=`.
3. `wikiat` if `@` is in s.
4. `punct` if s has no alphanumeric character.
5. `number` if s has a digit.
6. If s does not start with a space: `cont_cap` when the most recent token starting with a space has an uppercase first letter, otherwise `cont_low`.
7. If s starts with a space followed by an uppercase letter: `cap_initial` when the preceding token is one of ` .`, ` \n`, ` ?`, ` !`, ` =`, ` ;`, ` :` or a special token, otherwise `cap_mid`.
8. `function` if the lowercased word is in a fixed set of 90 closed-class and very frequent words (`the of and in to a was is for on as with by that from at his an he it were which had be are this but her not their its or has also after first one two been they who into have would she there when him than up over during other only them all new most out more three later some while before can could about between where these against both under many until including through because such then however no if being so may each did since`).
9. `low_word` otherwise.

# Distance, formatting and word pieces among supported and unsupported repeats

Exploratory and descriptive, 28 December 2026, written while [E026](../experiments/E026.md) was running. No E026 output was opened or awaited. CPU only, two niced read-only processes, no files written besides this chapter. Inputs: the first 52,016 rows of `.runs/E005/train.rows` (E024–E026 stream), `.runs/E005/validation.rows`, `.runs/E005/tokenizer.json` and `results/E019.npz` (cache and seed 42 A losses). Nothing here was recorded with `predict`, and it is not evidence for E026. **Contamination:** I had read the C-versus-D summaries in [understanding](../understanding.md) and the start of [training passages](training-passages.md) and [repeat examples](repeat-examples.md). The predictions below are therefore not blind to how C behaves. Related: [repeat control](repeat-control.md) · [repeat audit](repeat-audit.md) · [F027](../findings/F027.md) · [Q008](../questions/Q008.md).

## Short answer

- **R nearly equalizes distance and position.** Supported and unsupported repeats have almost the same distance to the last occurrence of the target (median 42 for q = 1, 45 for active q = 0, 34 without a match). The expected deficit shares by distance bin differ by at most 0.017 between C and R, and the mean position of the removed weight is 289 under R against 293–302 under C proxies. The position confound that separates C from D in [training passages](training-passages.md) is mostly absent from C versus R, because the seen mask already carries position.
- **R still changes which token types lose weight.** BPE continuation pieces receive 41–53% of C's deficit but 18% of R's. Function words go from 14–19% to 35% and formatting (layout, `@` markup, punctuation) from 14–15% to 22%. C versus R is a comparison of word pieces against function words and punctuation as much as of support against no support.
- **Distance is matched only in aggregate.** Within a class, unsupported repeats sit further back: median 75 against 50 for capitalized continuation pieces, 80 against 49 for lowercase pieces, 37 against 24 for function words. Mixture across classes cancels this, so any class-stratified C-versus-R readout compares different distances.
- **The copy source is not the last occurrence.** For 37% of eligible training labels the matching earlier successor is not the most recent occurrence of the token. Median source distance is 72 against 40 for the last occurrence. Recency alone understates how far back copying reaches.
- **Immediate repeats are a formatting special case.** At distance 1, 70.5% of seen labels are eligible and 95% are formatting, mostly the second `=` of a heading. That is the one distance bin where C puts clearly more eligibility than R (3.0% against 1.3% of the deficit).
- **Difficulty is the large residual confound.** On validation at every distance bin, seed 42 A loss on eligible repeats is 1–2 nats lower than on unsupported repeats. Active-but-misleading matches (k > 0, q = 0) are hardest: 3.61 nats. R moves an equal expected deficit onto these high-loss labels, so it removes more first-order signal per unit of weight there.

## Definitions and checks

Target t is `row[t+1]` given `row[≤t]`. History resets at row start and after a special token (≥ 8189). **Seen** means the target occurs in the visible history. **Distance d** is t + 1 minus the last input position holding the target token, so d = 1 is an immediate repeat. **Supported** means q > 0 from the E019/E022 suffix vote (ported from `gate.cpp` as in [training passages](training-passages.md)). Unsupported repeats are split into active matches with q = 0 and k = 0 (no matching suffix). Token classes use the heuristics from [training passages](training-passages.md); "continuation" is any piece without a leading space, "formatting" is layout, `@` markup and punctuation, and "heading" means the current line began with ` =`.

Checks: training eligibility is 0.15043617138236312, equal to E024 `copyable`. Every eligible label is seen. On validation, k and seen match the E019 cache exactly and q to within 3e-8. The cache's column 2 is **not** the raw distance (correlation −0.48 with d on seen positions), so d was recomputed. C's per-token weights were not saved, so deficit shares below use eligibility proxies (uniform over q > 0, proportional to q, or q = 1 only). R's expected deficit per seen label is the batch's eligible count over its seen count. That ratio ranges from 0.25 to 0.41 across the 3,251 batches, median 0.31.

## The training stream

| Seen group (train) | Labels | Median d (p10–p90) | d ≤ 8 | d > 128 | Continuation | Formatting | Function | Heading line | Later half |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| q = 1 | 2,476,325 | 42 (9–172) | 9.2% | 15.9% | 60.2% | 11.5% | 10.9% | 2.0% | 59.2% |
| 0 < q < 1 | 1,530,120 | 38 (5–176) | 15.8% | 16.5% | 10.9% | 21.6% | 33.0% | 6.1% | 69.3% |
| active, q = 0 | 3,493,529 | 45 (9–211) | 9.7% | 20.8% | 3.2% | 21.0% | 39.4% | 2.2% | 65.0% |
| k = 0 | 5,326,703 | 34 (7–166) | 13.4% | 14.4% | 10.9% | 28.6% | 44.6% | 2.0% | 52.4% |

Validation reproduces every column to within about 0.02.

**Eligibility by distance.** Among seen labels the eligible rate is 70.5% at d = 1, falls to 24–26% at d = 2–7, then rises gently to 33.6% at d = 64–127 and eases to 27.4% at d ≥ 256. Continuation pieces make up 3% of seen labels at d = 1 and 27% at d ≥ 256. Formatting goes the other way, from 95% to 8%. Distance and token type are therefore strongly linked even though support and distance are not.

**Expected deficit share by distance** (bins 1, 2–3, 4–7, 8–15, 16–31, 32–63, 64–127, 128–255, 256+):

| Arm | Shares |
|---|---|
| C, uniform on q > 0 | .030 .018 .054 .117 .196 .233 .188 .120 .043 |
| C, ∝ q | .028 .017 .051 .119 .201 .240 .190 .114 .041 |
| R | .013 .024 .065 .127 .201 .227 .175 .120 .049 |

**Expected deficit share by type:**

| Arm | Continuation | Formatting | Function | Mid-sentence capital | Heading line | Later half | Mean position |
|---|---:|---:|---:|---:|---:|---:|---:|
| C, uniform on q > 0 | .414 | .154 | .194 | .088 | .036 | .630 | 302 |
| C, ∝ q | .529 | .136 | .143 | .080 | .032 | .603 | 293 |
| R | .184 | .224 | .352 | .083 | .025 | .591 | 289 |

Real C weights are also lowest where the student's p is small, which pushes C's deficit further toward hard continuation pieces than either proxy.

## Short contexts from training

Seeded draws (`default_rng(20261228)`). `→ [x]` is the target. "prior" is the last earlier occurrence.

- **Immediate formatting repeat, q = 1, d = 1.** row 44462: "…late in that evening . ↵ = =" → [" ="]. The same pattern with k = 3 but q = 0 also occurs. Row 31315: "…residents . ↵ = = History = = ↵ = =" → [" ="]. The earlier `= =` was followed by "History", which splits the vote. Formatting at d ≤ 4 lands on both sides of the support line.
- **Short-range word piece, q = 1.** row 46963 (d = 6): "…Light Infantry brigades . The three brig" → ["ades"]. Row 26734 (d = 7): "…under Ray 's supervision . Ray '" → ["s"].
- **Long-range word piece, q = 1.** row 31285 (d = 320): "…he entered the Penins" → ["ular"], prior "…the Iberian Penins[ular]". Row 23448 (d = 221): "…Wilhelm Schulz and Korvet" → ["ten"].
- **Long-range piece, unsupported.** row 33886 (d = 314): "…Dai Ailian unex" → ["p"], prior "…comic stri[p]". Row 19405 (d = 230): "…CMLL World Middle" → ["we"], prior "…Junior Heavy[we]". The token repeats, but in a different word. These are seen only by accident of BPE.
- **Short-range function word, unsupported.** row 35043 (d = 3): "…between the boundary of the animal and" → [" the"]. Row 13648 (d = 2): "…at no charge as long" → [" as"]. R gives these a random share of C's deficit. C leaves them at weight 1.

Validation equivalents with seed 42 A loss: v368 "…settlers often react" → ["ed"] (unsupported, d = 402, 0.16 nats) and v32 "…from Hesperia to Neway" → ["go"] (q = 1, d = 167, 5.71 nats). Distance and support alone do not determine difficulty.

## Validation cells for C versus R

Seed 42 A loss in nats, validation, by distance bin [1,4) / [4,32) / [32,128) / [128,512]:

| Cell | Labels | Mean A | By distance (labels / A) |
|---|---:|---:|---|
| q = 1 continuation | 15,113 | 0.56 | 174/0.76 · 4,762/0.47 · 7,319/0.51 · 2,858/0.82 |
| q = 1 other | 9,563 | 2.33 | 609/0.70 · 4,136/1.80 · 3,549/2.81 · 1,269/3.46 |
| 0 < q < 1 | 15,712 | 2.33 | 1,175/0.52 · 5,730/2.01 · 6,217/2.68 · 2,590/3.05 |
| active q = 0, function | 14,768 | 2.82 | 291/2.44 · 5,733/2.40 · 6,038/2.90 · 2,706/3.56 |
| active q = 0, other | 19,193 | 4.25 | 417/1.67 · 6,649/3.43 · 7,894/4.47 · 4,233/5.37 |
| k = 0, function | 24,715 | 2.18 | 552/2.04 · 11,325/1.93 · 9,777/2.25 · 3,061/2.90 |
| k = 0, formatting | 15,072 | 1.62 | 1,204/0.92 · 8,222/1.65 · 5,017/1.63 · 629/2.59 |
| k = 0, continuation | 6,068 | 1.95 | 315/1.50 · 1,463/1.92 · 2,272/1.99 · 2,018/2.00 |

Supported continuation pieces are easy for A at every distance, with a mild rise beyond 128. Supported whole words rise steeply with distance. Unsupported continuation pieces are flat at about 2 nats, because they are generic suffixes like "ed".

## Falsifiable qualitative predictions

Unit: per-token plain raw loss of C′ (or the mean of C and C′ if both are kept) minus R on the 525 validation rows, 95% bootstrap over rows (2000 resamples, `default_rng(20261228)`). These are proposals for review, not frozen forecasts. They do not change E026's decision rule.

1. **Sign split by support.** C − R > 0 on q = 1 continuation pieces (15,113) and C − R < 0 on active q = 0 repeats (35,191), both intervals excluding zero. *Falsified* if either interval contains zero. Moving the weight inside the seen set would then not be visible at the level of labels, and E026's absent result would have to be read without a seen-side mechanism.
2. **The penalty follows the vote, not recency.** For q = 1 continuation pieces, C − R at d ≥ 128 is at least half of C − R at 4 ≤ d < 32. *Falsified* if the far-to-near ratio is below 0.5. Then C's penalty mainly damages short-range copying, and distance, not support, is the relevant axis for future weighting rules.
3. **Easy formatting is insensitive.** On seen formatting labels with d < 4, |C − R| < 0.05 nats. Both arms keep most effective signal on labels with high p. *Falsified* if R is worse by 0.05 nats or more. Then random deficits on markup are not harmless, and the type composition of R's deficit becomes a confound in itself.
4. **R's cost tracks difficulty.** R − C is larger on active q = 0 "other" labels (A 4.25 nats) than on k = 0 formatting (A 1.62), by more than 0.02 nats, with the interval for the difference excluding zero. *Falsified* if the difference reverses or contains zero. Then R's harm on repeats does not scale with first-order signal, contrary to the [accounting caveat](repeat-control.md).
5. **No position artifact on absent targets.** On absent labels, |(C − R) in the later half − (C − R) in the earlier half| < 0.02 nats. *Falsified* if this is 0.02 or more with an interval excluding zero. Then position still enters despite the near-identical deficit position profiles above, for example through the time course of weights during training.

## What this means for interpreting E026

- **Equalized by R:** absent weight (exactly 1), the per-batch multiset and sum, and approximately the distribution of deficit over distance and position.
- **Still confounded:** token type (word pieces against function words and punctuation), formatting share, distance within each class, copy source distance, and student difficulty or p-alignment. A generic-emphasis result for E026 would imply that this type change does not matter for absent identity. A targeting result could still reflect type rather than support.
- **Cheaper next control.** Permuting within (class, distance bin) cells inside the seen set would hold type and distance fixed while scrambling support. A shuffle among eligible labels only, as already proposed, isolates p-alignment.

## Case study: section transitions and list rows

This section was added later the same day and is still exploratory. As before, no E026 output was opened. I did not open the E025 loss arrays either. The rendering marks each *target*: `[[x]]` means q = 1, `[x]` means 0 < q < 1, `{x}` means absent and plain text means seen without support. ↵ is ` \n`.

**Template 1: a section transition.** Training row 10, targets 205–254:

> …{ forced} to{ am}{put}{ate}{ his}{ own}{ right}{ arm} in{ order} to{ free}{ himself} .{ ↵}{ =} ={ Broad}{cast} and{ reception} =[ =] ↵[[ =]][[ =]] ={ R}{at}{ings} =[ =][ =] ↵ "{ Roy}{ '}s{ W}{ed}{ding} "{ originally}{ aired}{ on}{ NBC} on{ September}{ 27} …

Row 3 has the same shape: ". ↵ = = History = = ↵ = = = Previous designations = = = ↵ Upon its inception in 1921 …". Four kinds of label sit side by side:

- **Supported structure:** the second and third `=` and the ` ↵`. q = 1 or a split vote, and easy for the model.
- **Absent template vocabulary:** section titles such as "Broadcast and reception", "Ratings" and "History". They are new to the window, but WikiText reuses them across thousands of articles, so a model can predict them from parameters.
- **Absent section openers:** "originally aired on NBC on September 27". These are ordinary absent prose, standing where a new topic begins.
- **Absent names:** "Roy 's Wedding". This is the lexical novelty that F026 and F027 describe.

**Template 2: a list row.** Training row 19240, targets 200–299, part of a timetable:

> …[[ ↵]][[ Bond]][[i]][[ Jun]][[ction]][[ ,]][[ all]][[ stations]][[ to]][[ Central]][[ ,]][[ Red]][[fer]][[n]][[ ,]][ W][[oll]][[i]][[ Creek]][[ ,]][ H][[ur]][[st]][[ville]][ ,][ P][[ens]][[h]][[ur]][[st]] …

Here, nearly every label is supported *content*: station names that copy from the previous line. The list structure makes content copyable, so "formatting" and "copyable" are separate axes. C removes most of the weight from such rows. R spreads that weight across every seen label in the batch, so list rows get much of it back.

### A reproducible structure mask

Split each row into lines at ` \n` (id 315) or a special token. Each target `row[t+1]` belongs to the line that contains it.

1. **heading:** the line starts with ` =` (id 299) and its start is visible in the row. It includes the markers and the title words.
2. **section lead:** the next 10 non-newline targets after a heading line.
3. **list line:** at least 8 non-newline tokens, and either at least 35% of them are ` ,`, ` (`, ` )`, ` ;`, ` –`, ` "`, `@` markup or digit-bearing tokens, or there are 3 or more ` ,` and no ` .`.
4. **prose:** everything else, including a partial first line whose start is cut off.

Validation counts, with seed 42 A loss in nats:

| Context | Targets | Absent (share of absent) | Eligible (share of eligible) | Eligible rate among seen | A, absent | A, seen |
|---|---:|---:|---:|---:|---:|---:|
| prose | 255,699 | 133,830 (95.9%) | 37,130 (91.9%) | 30.5% | 4.76 | 2.58 |
| heading | 5,599 | 2,261 (1.6%) | 1,461 (3.6%) | 43.8% | 3.58 | 0.76 |
| section lead | 4,904 | 2,329 (1.7%) | 1,174 (2.9%) | 45.6% | 4.51 | 2.35 |
| list line | 2,598 | 1,090 (0.8%) | 623 (1.5%) | 41.3% | 4.83 | 2.53 |

On the first 8,000 training rows the context shares are 95.1 / 2.1 / 1.9 / 0.9%. 366 of the 525 validation rows contain a heading. I checked the mask by eye on the passages above and a few others, but did not audit it systematically.

### How the distinction could change the reading of E026

- **Absent side.** E026's ρ pools every absent target. Structural contexts hold only 4.1% of absent tokens, but heading titles are much easier than prose (3.58 against 4.76 nats) because they come from a shared template. Suppose C's absent gain, which R either keeps or loses, sits disproportionately in titles and section leads. Then a "generic emphasis" or "targeting" verdict would describe how the models learn WikiText's article template, not how they handle new words. Q008 would then need a prose-only ρ.
- **Seen side.** "Supported" covers two different things: easy supported structure (heading markers, seen A 0.76, where C's weight stays near 1) and dense supported content in lists (where C's weight is lowest). If R's seen-side recovery is largest on list content, the cost of C is concentrated in repetitive templates. If not, the cost lies in ordinary prose repeats. The [matched readouts](matched-readouts.md) located it by support class, not by template.

### Test with per-token validation losses

E026 saves plain per-token validation losses for each arm as `results/E026-C.npy` and `results/E026-R.npy` (`np.save` in [weighted.py](../../experiments/schedule/weighted.py)). A is `results/E019.npz["42"]`. Plain absent loss combines the identity and absent-mass terms. These are proxies for E026's I, not replacements. All intervals are row bootstraps (2000 resamples, `default_rng(20261228)`).

- **S1, structural share.** Structural contexts' share of C's absent gain, Σ(A − C) over structural absent tokens divided by Σ(A − C) over all absent tokens, stays below twice their token share (0.081). *Falsified* if the lower bound of the interval exceeds 0.081.
- **S2, prose-only ρ.** The plain ρ = Σ(A − R)/Σ(A − C) on prose absent tokens differs from the all-absent plain ρ by less than 0.1. *Falsified* by a difference of 0.1 or more. Then report E026's verdict as template-sensitive alongside the frozen rule. Do not replace the rule.
- **S3, list content.** Per token, C − R on q = 1 labels in list lines exceeds C − R on q = 1 prose labels. Only 407 such list labels exist on validation, so an interval that includes zero counts as *underpowered*, not as falsified. A reversed sign with an interval excluding zero falsifies it.
- **S4, heading lines.** |C − R| on seen heading-line labels is below 0.03 nats.

**Noise caution.** Swapping in seed 43 and seed 42 A as stand-ins gives cell-level differences of 0.04–0.19 nats (for example, 0.14 on q = 1 continuation pieces). Row bootstraps do not capture training noise. C′ and R share their initialization and data, so their noise should be smaller. But E026 provides only an aggregate C-versus-C′ floor, because E024 did not save C's per-token losses. Treat cell thresholds below about 0.05 nats as fragile.

### Executable check

The snippet is CPU-only and read-only, and needs no training. It covers S1–S4 and the strongest earlier predictions, 1 and 2. I smoke-tested it only with the stand-ins `E019:43 E019:42`, whose numbers mean nothing for E026. Run it after E026 has finished:

```sh
cd sample-efficiency
PYTHONDONTWRITEBYTECODE=1 nice -n 19 ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python -B - \
  results/E026-C.npy results/E026-R.npy <<'EOF'
import sys, numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file('.runs/E005/tokenizer.json'); S = [tok.decode([i]) for i in range(8192)]
z = np.load('results/E019.npz'); cache, A = z['cache'], z['42']           # A: seed 42 reference
load = lambda p: z[p[5:]] if p.startswith('E019:') else np.load(p)
Cl, Rl = load(sys.argv[1]), load(sys.argv[2])
X = np.fromfile('.runs/E005/validation.rows', dtype='<u2').reshape(525, 513); Y = X[:, 1:]
size = np.array([len(tok.id_to_token(i)) for i in range(8189)] + [0] * 3)
valid = size[Y] > 0; seen = cache[:, :, 2] > 0; absent = valid & ~seen
q, k = cache[:, :, 4], cache[:, :, 1]
cont = np.array([not s.startswith(' ') for s in S])[Y] & valid           # BPE continuation piece
NL, EQ, COMMA, PERIOD = 315, 299, 263, 271
LISTY = np.array([i < 8189 and (S[i] in (' ,', ' (', ' )', ' ;', ' –', ' "') or '@' in S[i]
                  or any(c.isdigit() for c in S[i])) for i in range(8192)])
struct = np.zeros((525, 512), np.int8)   # 0 prose, 1 heading line, 2 section lead (10 targets), 3 list line
dist = np.zeros((525, 512), int)
for r in range(525):
    x = X[r]; last = {}
    for t in range(512):
        a = int(x[t]); last = {} if a >= 8189 else last
        if a < 8189: last[a] = t
        y = int(x[t + 1]); dist[r, t] = t + 1 - last[y] if (a < 8189 and y in last) else 0
    cuts = [1] + [i + 1 for i in range(1, 513) if x[i] == NL or x[i] >= 8189]
    cuts = [c for c in cuts if c <= 512] + [513]; lead = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        seg = x[a:b]
        if not len(seg): continue
        head = (a > 1 or x[0] >= 8189 or x[0] == NL) and seg[0] == EQ   # line start must be visible
        body = seg[seg != NL]
        listy = len(body) >= 8 and (LISTY[body].mean() >= 0.35 or ((body == COMMA).sum() >= 3 and not (body == PERIOD).any()))
        for p in range(a, b):
            if head: struct[r, p - 1] = 1
            elif lead > 0 and x[p] != NL: struct[r, p - 1] = 2; lead -= 1
            elif listy: struct[r, p - 1] = 3
        if head: lead = 10
assert ((dist > 0) == seen).all()
rng = np.random.default_rng(20261228); I = rng.integers(0, 525, (2000, 525))
def boot(diff, m):                       # pooled per-token mean of diff over mask m, row bootstrap
    s, n = (diff * m).sum(1), m.sum(1); est = s.sum() / n.sum()
    b = s[I].sum(1) / np.maximum(n[I].sum(1), 1); return est, *np.percentile(b, [2.5, 97.5]), int(m.sum())
def ratio(num, den, m):                  # ratio of pooled sums with row bootstrap
    a, b = (num * m).sum(1), (den * m).sum(1)
    return a.sum() / b.sum(), *np.percentile(a[I].sum(1) / b[I].sum(1), [2.5, 97.5])
st = struct > 0
print('S1 structural share of absent A-C:', ratio((A - Cl) * st, A - Cl, absent), 'token share', (absent & st).sum() / absent.sum())
print('S2 plain rho absent all          :', ratio(A - Rl, A - Cl, absent))
print('S2 plain rho absent prose        :', ratio(A - Rl, A - Cl, absent & ~st))
print('S3 C-R q=1 list lines            :', boot(Cl - Rl, valid & (q == 1) & (struct == 3)))
print('S3 C-R q=1 prose                 :', boot(Cl - Rl, valid & (q == 1) & ~st))
print('S4 C-R seen heading lines        :', boot(Cl - Rl, seen & (struct == 1)))
print('P1 C-R q=1 continuation          :', boot(Cl - Rl, seen & (q == 1) & cont))
print('P1 C-R active q=0                :', boot(Cl - Rl, seen & (q == 0) & (k > 0)))
near = boot(Cl - Rl, seen & (q == 1) & cont & (dist >= 4) & (dist < 32))
far = boot(Cl - Rl, seen & (q == 1) & cont & (dist >= 128))
print('P2 C-R q=1 continuation near/far :', near, far, 'far/near', far[0] / near[0])
EOF
```

## Limitations

One stream and one seed's A losses. The classes and structure mask are heuristics, and the mask was checked by eye only. Deficit shares are proxies, because C's per-token weights were not retained. The examples are anecdotes drawn with fixed seeds. Validation rows have been reused since E019. Plain per-token losses cannot separate identity from absent mass.

## Reproduction

Run from the project root with `PYTHONDONTWRITEBYTECODE=1 nice -n 19 ~/repos/forgejo/kasperjunge/bloodgpt/.runs/wiki/env/bin/python -B -` on a heredoc. The suffix vote and classes are the `feats` port and rules in the [training passages appendix](training-passages.md#appendix-reproduction). The distance adds `last[y]` per row with reset at specials: `d = t + 1 − last[y]` if y is in the visible history. The source distance is t + 1 minus the latest matching successor position whose token equals the target. The heading flag is set when the first token of the current line is 299 (` =`). The training pass took 30 s.

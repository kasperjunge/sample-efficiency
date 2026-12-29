# Same token, same row: when does a repeat have copy support?

Exploratory qualitative panel, 28 December 2026, written while [E026](../experiments/E026.md) was running. No E026 output was opened. Inputs were `.runs/E005/validation.rows`, `.runs/E005/tokenizer.json` and `results/E019.npz` only (CPU, read-only). The A losses below come from the `42` array in `results/E019.npz`, the seed 42 E005 raw cooldown, which is E026's reference A. The author had read the E025 C-versus-A and C-versus-D results in [copy panel](copy-panel.md) beforehand, so the panel is not blind to how targeted weighting behaves on seed 43. Nothing was recorded with `predict`. This is not evidence for or against E026. Related: [repeat control](repeat-control.md) · [training passages](training-passages.md) · [copy panel](copy-panel.md) · [F027](../findings/F027.md) · [Q008](../questions/Q008.md).

## Why this contrast

C lowers the weight only on labels with a positive suffix vote (q > 0), and only where the student's p is small relative to the teacher's odds. R gives the same multiset of weights to every seen label in the batch at random. Absent labels keep weight 1 in both. So C and R differ only on seen labels, and the difference depends on whether a seen label had copy support.

Earlier panels compared different tokens across support classes, so token identity, frequency and class were confounded with support. Here each item fixes the row and the token ID. Both positions are seen (the token already occurs since the last special token). Only the suffix vote differs:

- **t_supported:** q = 1 and k ≥ 2, a suffix of length 2 or more whose every earlier successor was this token.
- **t_unsupported:** k = 0. The preceding token has no earlier occurrence with a successor, so no vote exists. That rules out both the E022 teacher and the 5% fixed rule.

Validation positions are never trained, so any C − R difference here shows what each arm learned to do in such contexts. It is not the weight these labels received.

## Indexing and checks

Entries are zero-based `[row, t_supported, t_unsupported]`. Loss index t scores `rows[row, t+1]` given `rows[row, ≤t]`, with `rows` read as `<u2` and reshaped to (525, 513). Cache columns: 0 n, 1 k, 2 recency r (seen ⇔ r > 0), 4 q. For every item I checked `rows[i, t_s+1] == rows[i, t_u+1]`, r > 0 at both positions, and k, q exactly as listed. I also recomputed the suffix votes with E019's `matches()`. The votes column lists the successors of the matching earlier positions.

## Panel

↵ marks ` \n`. Excerpts end at the conditioning token. The target follows the arrow. A is seed 42 raw loss in nats.

| [row, t_s, t_u] | Target | Supported context (k) → target | Unsupported context (k = 0) → target | A at s / u |
|---|---|---|---|---:|
| **Function words** | | | | |
| [246, 234, 245] | ` to` | "…lower court . Taylor appealed" (2) | "…of the United States , which declined" | 1.001 / 1.583 |
| [279, 182, 191] | ` in` | "…Really Trying . He starred" (2) | "…the 2012 horror film The Woman" (→ *in Black*) | 0.424 / 2.976 |
| [430, 88, 117] | ` the` | "…Imelda Staunton made Order of" (3, → *the Phoenix*) | "…award nominations , and he received" | 0.689 / 2.282 |
| **Punctuation** | | | | |
| [183, 315, 317] | ` ,` | "…Native America ( AK Press" (4) | "…( AK Press , 2002" | 1.466 / 1.786 |
| [271, 473, 467] | ` "` | 'so @-@ called " Lady of Tikal' (4, closing quote) | "…that of the so @-@ called" (opening quote) | 1.297 / 0.661 |
| [391, 375, 385] | ` .` | "…in violation of the constitution" (2) | "…But they put very little of this into practice" | 1.665 / 1.324 |
| [64, 223, 219] | ` =` | "↵ = = Ecology = = ↵ =" (2) | "↵ = = Ecology" | 0.000 / 0.490 |
| **Name-like words** | | | | |
| [73, 227, 235] | ` Forest` | "…of the Hiawatha National" (4) | "…enters the Lake Superior State" | 2.709 / 2.921 |
| [267, 283, 359] | ` River` | "…US 2 across the Menominee" (4) | "…MDOT replaced the Sturgeon" | 0.364 / 1.956 |
| [160, 447, 391] | ` Tour` | "…another performance from the Elevation" (4) | "…from Boston during the Elevation" | 3.527 / 3.115 |
| **Word-internal pieces** | | | | |
| [364, 119, 49] | `u` | "…Yet with the Phuoc T" (4) | "…dominance over Phuoc T" (first *Phuoc Tuy*) | 0.396 / 3.546 |
| [237, 260, 194] | `ly` | "…released features Lead Bel" (2) | "= = Recordings and adaptions = = ↵ Lead Bel" | 1.221 / 4.701 |
| [328, 392, 385] | `le` | "…the Role of Armed Strugg" (3) | "…Reflections on the Ro" (*Role*) | 0.305 / 3.892 |
| [384, 431, 388] | `ions` | "…imino @-@ Nazarov cyclization react" (4) | "…retro @-@ Nazarov cyclization react" | 0.440 / 1.022 |
| [233, 340, 399] | `ation` | "…to trap the oxyallyl c" (4, *cation*) | "…show dramatic rate acceler" | 2.715 / 0.980 |
| [101, 331, 325] | `back` | "…as a halfback and one as a full" (3) | "…three touchdowns as a half" | 1.513 / 2.885 |
| **Lowercase words and numbers** | | | | |
| [221, 269, 231] | ` fields` | "…six tennis courts , four softball" (4) | "…four softball fields , three soccer" | 5.099 / 5.556 |
| [179, 351, 356] | ` forces` | "…significant air , ground and naval" (2) | "…naval forces . However , these" | 2.729 / 3.308 |
| [272, 320, 243] | ` interchange` | "…three @-@ level , modified cloverleaf" (4) | "…massive five @-@ level freeway" | 0.808 / 6.812 |
| [273, 15, 59] | ` 2008` | "Slammiversary ( 2008 ) = ↵ Slammiversary (" (4) | "…took place on June 8 ," | 3.762 / 1.736 |

The panel holds three kinds of contrast:

- **Same phrase, first versus later instance:** Elevation Tour, Phuoc T|u, Lead Bel|ly, Nazarov cyclization react|ions. The unsupported instance is the first in the row because its predecessor is new there.
- **Same token in a different word or role:** Ro|le versus Strugg|le, c|ation versus acceler|ation, opening versus closing quote, ` the Phoenix` versus ` received the`.
- **Same token two to ten positions apart:** ` ,` after *AK Press* and after *2002*, ` forces`, ` Forest`, ` .`.

[64, 223, 219] is a ceiling control. A has near-zero loss on the supported position. The C weight formula w = p/(p+u) leaves w ≈ 1 when p ≈ 1, so C and R should not differ there. [233, 340, 399] and [273, 15, 59] reverse the usual ordering: A finds the supported position harder. They help check that any C − R gap tracks support rather than difficulty.

## What C versus R could tell us

Per item, let Δ = (C − R) loss. The difference-in-differences is Δ_s − Δ_u, which cancels anything about the token and row common to both arms.

- **Copy-specific (C targets copyable repeats):** Δ_s > 0 with Δ_u ≈ 0 or negative, so Δ_s − Δ_u > 0. The gap should be largest on word-internal pieces and name-like items with high A loss at s, where C's deficit was largest. C then looks like A on seed 43 ([copy panel](copy-panel.md): C barely improves on repeated word pieces). R improves on supported repeats like any ordinary repeat.
- **Generic emphasis (only the absent-versus-seen balance matters):** Δ_s ≈ Δ_u ≈ 0. C and R lose similar amounts relative to A on both positions.
- **R spreads the damage:** Δ_s > 0 but Δ_u < 0, with R worse than C on unsupported repeats. R moved weight from copyable to non-copyable seen labels. This is the predicted signature of the shuffle itself, and it is distinct from the copy-specific pattern only if Δ_u is clearly negative.
- **Controls:** Δ ≈ 0 on [64, 223, 219]. On the reversed items, a positive Δ_s − Δ_u still points to support, because A's difficulty runs the other way.

Caveat from [repeat control](repeat-control.md): C's deficit tracks low student p, while R's does not. A positive Δ_s − Δ_u therefore mixes copy support with p-alignment. Single positions are noisy. Read the panel only beside the aggregate.

## Aggregate version

Unit: a (row, token ID) group with at least one supported and one unsupported position. Average Δ over the group's supported positions and separately over its unsupported positions. Then average Δ_s − Δ_u over groups, by class. For uncertainty, bootstrap over rows. For a noise floor, apply the same statistic to C − C′ (identical rule, so the expectation is 0). Also report A − C and A − R per side so that each arm's absolute shift is visible.

Masks require target < 8189, sizes > 0, n > 0 and r > 0. Classes use the [training passages](training-passages.md#appendix-reproduction) rules at the first supported position. Grammar covers function, punct, layout and wikiat. Name-like covers cap_mid and cont_cap.

| Class | Strict groups (q = 1, k ≥ 2 vs k = 0) | Strict positions s / u | Mean A s / u | Broad groups (q > 0 vs q = 0) | Broad positions s / u | Mean A s / u |
|---|---:|---:|---:|---:|---:|---:|
| All | 3407 (522 rows) | 6143 / 12,934 | 1.463 / 2.449 | 9868 (525 rows) | 23,754 / 44,341 | 2.154 / 2.910 |
| Grammar | 1648 | 2692 / 10,155 | 1.234 / 1.675 | 4874 | 13,129 / 34,297 | 1.530 / 1.887 |
| Name-like | 1002 | 2238 / 1486 | 1.479 / 3.382 | 2257 | 5248 / 4789 | 2.675 / 4.260 |
| cont_low pieces | 426 | 739 / 770 | 0.601 / 1.735 | 859 | 1878 / 1534 | 0.730 / 1.856 |
| low_word | 254 | 336 / 404 | 3.922 / 4.649 | 1198 | 1892 / 2336 | 4.278 / 4.903 |
| Other (number, cap_initial) | 77 | 138 / 119 | 2.797 / 3.579 | 680 | 1607 / 1385 | 2.953 / 3.586 |

Lead with the strict version. Broad unsupported positions include k > 0, q = 0 (misleading templates), which C also left at weight 1 but whose context resembles copying. Report them as a separate column instead of pooling. Mean supported t is about 304 versus 250 for unsupported. The within-group difference removes most position effects, because both arms share the same positions.

## Selection method

1. Masks: S = seen ∧ q = 1 ∧ k ≥ 2 and U = seen ∧ k = 0.
2. For each group with both, take the (t_s, t_u) pair minimizing |t_s − t_u| (first minimum over sorted lists). Keep the pair if both positions get the same token class: 3100 pairs.
3. Filter to A at s ≥ 0.3 (room for C to lose) and |t_s − t_u| ≤ 80: 1440 pairs. For function words and punctuation, keep only ` the of and a in to was` and ` , . " ( )`.
4. List about 12 evenly spaced pairs per class. **Pick by hand for interpretability.** That choice is discretionary. The ceiling control [64, 223, 219] is the fourth layout draw from one shared `default_rng(2602)`. That generator drew `rng.choice(len(P), 6, replace=False)` over the step-2 pairs of each class in the order function, punct, layout.

Steps 1–3 are deterministic, so the aggregate does not depend on step 4.

## Limitations

- Token classes are heuristic regexes, and the class can change between positions (cap_initial versus cap_mid). The panel requires matching classes. The aggregate classifies by the supported position.
- The unsupported position is often the first instance of a phrase, so it has less in-row evidence. The difference-in-differences controls for this only to the extent that C and R respond to it equally.
- A losses were visible during selection.
- One seed. Validation rows have been reused since E019.
- E026 scores raw losses with copying off at inference. The fixed 5% rule is not part of this comparison.

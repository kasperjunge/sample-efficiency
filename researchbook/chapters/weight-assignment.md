# Which part of a label's weight matters?

Exploratory synthesis, 28 December 2026, written while [E027](../experiments/E027.md) was running. No E027 output, log or progress file was opened. This is not evidence about E027 and changes none of its frozen criteria. Builds on the [audit](copyable-audit.md) and [copyable contexts](copyable-contexts.md). Related: [F029](../findings/F029.md) · [F028](../findings/F028.md) · [Q008](../questions/Q008.md) · [R010](../reflections/R010.md) · [first mentions](first-mention-errors.md) · [repeat examples](repeat-examples.md).

## The decision

C's detached weight on a copyable label is w = p/(p + g q/(1−g)). K keeps the batch's multiset of copyable weights but deals them out at random. If E027 shows that the assignment matters, the next run should keep the part of the assignment that carries the effect and break the rest. Three explanations call for different follow-ups:

| Explanation | What the weight tracks | What K breaks | Next run if favored |
|---|---|---|---|
| Student difficulty | the evolving student's p | the link between low p and low weight | teacher-only weight: frozen A43 p in the formula, so the weight no longer depends on the student |
| Teacher confidence | q, k and the gate odds u = q·e^z | the link between strong votes and low weight | K-u: permute within quantile bins of u |
| Repeated-word correlation | the shared fate of repeats of one target within a row | within-cluster correlation. Repeats of one name get similar weights under C and independent draws under K. | cluster-block K: permute whole within-row clusters as units |

[Copyable contexts](copyable-contexts.md) already crosses q with frozen confidence. This chapter adds the third axis and checks whether the permutation pool is homogeneous enough for these readings to make sense.

## Stress test: is the copyable pool exchangeable?

**Method.** CPU only, no model. Recomputed q with the suffix rule in [copy_screen.py](../../experiments/schedule/copy_screen.py) (longest match up to k = 4 since the last special token, q = share of successors equal to the true target). On 21 evenly spaced validation rows the result matched `results/E019.npz` q exactly (max error 0). Then applied the rule to 40 evenly spaced training batches from `.runs/E005/train.rows` (steps 0 to 3250, 16 rows each, the order used in [weighted.py](../../experiments/schedule/weighted.py)). That is 1.2% of training batches. Word-internal pieces are a tokenizer proxy: the token does not begin with a space or newline marker and starts with a letter or digit. Gate odds u need model activations, so teacher confidence here means q and k only.

| Per batch, copyable labels (q > 0) | Mean | Range across 40 batches |
|---|---:|---:|
| Share of the 8192 labels | 0.153 | 0.126 to 0.173 |
| Strong votes, q = 1 | 0.62 | 0.56 to 0.67 |
| Weak votes, q ≤ 0.5 | 0.34 | 0.29 to 0.38 |
| Word-internal pieces, strong votes | 0.61 | 0.51 to 0.68 |
| Word-internal pieces, weak votes | 0.08 | 0.03 to 0.14 |
| Same target as another copyable label in the row | 0.73 | 0.65 to 0.78 |
| ... in groups of five or more | 0.34 | 0.26 to 0.40 |
| Effective number of rows contributing | 14.7 of 16 | 13.3 to 15.6 |

The copyable share agrees with the whole-run fraction of 0.1504 recorded for E025 ([audit](copyable-audit.md)). Validation looks like training: strong share 0.61, word-internal pieces 0.60 among strong and 0.07 among weak votes.

**What this says.**

- *Across batches, K is stable.* Composition varies little and no row dominates a batch. K is not driven by a few odd batches or long documents.
- *Within a batch, the pool is not homogeneous.* Strong votes are mostly word-internal pieces of repeated names. Weak votes are mostly grammar words with competing successors. Under C, the strong votes have lower weight for the same p. K therefore mixes two populations. It is exchangeable only if their weights did not matter, which is the hypothesis under test.
- *Teacher confidence and repeated words are confounded.* Strong vote and word-internal piece go together 61% versus 8%. A K effect organized by q could equally come from token type.
- *Clusters are the norm.* Three quarters of copyable labels repeat a target already copyable in the same row. Under K, a 20-label cluster receives roughly the batch average in total, with little variance. Under C it receives a correlated block. Explanations based on repeated words can only be tested where clusters exist, and that covers most of the pool.

## A qualitative design that separates the three

Use the validation C, R and K losses from E027 only after reading its own verdict. Add two label-dependent axes to the q × A43 grid in [copyable contexts](copyable-contexts.md):

- **Mention order** of the target within the row's copyable labels: first, second, third or later.
- **Piece type**: word-internal versus word-initial.

Read K − C and K − R in three slices, each holding two axes fixed:

1. **Difficulty slice.** Fix q = 1 and piece type, vary A43 confidence. Student difficulty predicts that K − C changes with confidence.
2. **Teacher slice.** Fix piece type and mention order ≥ 2, vary q (and k). Teacher confidence predicts that K − C changes with q here, even among word-initial grammar pieces.
3. **Cluster slice.** Fix q = 1 and piece type, compare isolated copies (no other copy in the row) with the third and later mentions of clustered targets. Repeated-word correlation predicts that K − C is concentrated in later mentions and near zero for isolated copies with the same q.

Read the predictions with the falsifiers in [copyable contexts](copyable-contexts.md): an effect counts only beyond the C − Cref floor, report medians and signed shares, and pull four examples per slice from a seeded draw. The slices give a direction, not a verdict. Explanations can coexist. A follow-up should be chosen by the slice with the clearest effect beyond floor.

## Failure case: grouping by token identity

Training row 30657 (batch 1916) is about the *Order of the Phoenix*. ` the` appears as a target 29 times and is copyable 21 times. Its q depends on the match, not on the word:

| t | Context → target | k | Matches | q |
|---:|---|---:|---:|---:|
| 42 | "and a member of the Order of" → ` the` | 1 | 2 | 0.50 |
| 115 | "aster and leader of the Order of" → ` the` | 4 | 1 | 1.00 |
| 243 | "and a member of the Order of" → ` the` | 4 | 3 | 1.00 |
| 260 | "man as Severus Snape ," → ` the` | 1 | 8 | 0.25 |
| 340 | "Minerva McGonagall ," → ` the` | 1 | 11 | 0.27 |

A repeated-word analysis keyed on token ID or exact word would treat these as one cluster and average over strong phrase copies and weak grammatical uses. The same label at t = 42 and t = 243 has identical text, but its q is 0.5 at the first and 1.0 at the later because the match lengthened. A q = 1 label at t = 115 rests on a single match, so a "confident" teacher can have one vote. Define clusters by target ID and q class together, report k alongside q, and never read a cluster's mean as a property of the word.

## Practical tradeoffs

- **Cost.** All three slices use CPU on existing validation losses and take minutes. Each follow-up run costs about as much as one E027 student. Disk has about 4 MiB left after E027, so another student needs a new budget.
- **What cannot be recovered.** C's training weights and p were never saved ([audit](copyable-audit.md)). The slices show what each arm learned in validation contexts, not the weights a label received. A43 is a proxy for difficulty. The difficulty slice is the weakest of the three for that reason.
- **Confounds the slices do not remove.** Strong votes come earlier in the row and have longer matches. Clusters co-occur with names. Mention order correlates with distance and row position ([repeat distance](repeat-distance.md)). Row boundaries hide cross-row repeats ([first mentions](first-mention-errors.md)).
- **Teacher confidence is only partly observed here.** Without the gate, u cannot be reconstructed on CPU. K-u needs the teacher pass that E027 already runs.
- **Scope.** One seed, one permutation per arm, the reused 525-row validation split and a 1.2% training sample for the stress test. The groups condition on the true label, so none of them can be used as a prefix-only gate feature.

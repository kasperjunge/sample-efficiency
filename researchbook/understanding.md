# How much generalization do we get from a training byte?

At our current budget the model sees about one target per parameter. The [cooldown](findings/F008.md) and [joint copying](findings/F024.md) each improved compression by more than 0.03 BPB in their respective seed-42 comparisons. This makes the speed of learning as important to test as the choice of evidence we give the model.

## Where the evidence leads

With exact source token counts, [the repeated predecessor mattered](findings/F041.md). The [decoded cases](evidence/EV042.md) include cross-topic reuse, word fragments and a stronger gain elsewhere on the same target. This weakens a uniform token-frequency explanation. The remaining questions include persistence and whether broader context explains some of the advantage.

The [decoded E032–E036 examples](chapters/transfer-examples.md) narrow the interpretation of local reuse. In E036, 518 of 690 completions were the token ` the`. Even after the same predecessor, one update raised its probability twice and lowered it once in a single passage. Differences in source frequency tracked which update helped more on individual probes. A uniform token boost would cancel in the paired comparison. We still need to distinguish context-dependent frequency effects from learning adjacency.

At matched pattern similarity, [exact letter-token pairs](findings/F040.md) helped at the second token of the pair. Those positions made up only 1.05% of the probe targets. The [whole-passage effect](findings/F039.md) was unresolved. We have evidence for immediate local reuse, with persistence and transfer beyond the pair still open.

[Removing all shared adjacent token pairs](findings/F038.md) left an uncertain overall advantage. The clearest relative effect was on frequent letter tokens, where the model lost less on closer matches. This distinction between positive transfer and reduced interference matters for curriculum design. Because the selection and pattern definition changed, the [comparison with E034](evidence/EV040.md) cannot identify the effect of phrase reuse alone.

[Transfer between intact articles](findings/F037.md) persisted without any shared uncommon token. Common targets showed the clearest advantage. Better matching also selected more shared two-token phrases. The [exact phrase control](evidence/EV039.md) had only three groups. We still cannot separate phrase repetition from more general pattern learning.

[One-step transfer](findings/F035.md) was stronger for passages sharing local token patterns, even with approximate vocabulary matching. The [stricter exploratory checks](evidence/EV037.md) leave a lexical explanation open. In the [fixed-token crossover](findings/F036.md), the alignment advantage was uncertain and nearly zero on tokens absent from the source. The manipulated patterns were less separated and both probe orders were artificial, so vocabulary alone remains one possible explanation. Both diagnostics concern local transfer at one checkpoint. We do not yet know whether scheduling related passages improves lasting generalization.

The best joint model reached **1.278022 BPB**, still 0.028022 above 1.25. [Consolidation](findings/F031.md) showed why better predictions on one class are an incomplete guide. A simple discount preserved most of the conditional identity benefit on one seed while losing overall. [More than half](chapters/local-novelty.md) of locally absent tokens had appeared earlier in their article. We have evidence for a useful decoder change, with its mechanism and transfer still open.

The [broader review](chapters/survey.md) makes a stronger ordinary decoder our first challenge. [Better matrix updates](questions/Q010.md) could narrow the benefit of joint copying or strengthen both models. [Local composition](questions/Q011.md) and [shared phrase summaries](questions/Q012.md) address the complementary problem of recognizing short phrases and learning what persists over several predictions. These are untested proposals. [R014](reflections/R014.md) keeps the goal unchanged.

## How we reached this view

[The seed 43 comparison](findings/F030.md) reproduced the repeat-only loss. Restricting the shuffle to copyable positions preserved 87.5% of the identity gain but fell outside the absolute tolerance. The [audit](chapters/copyable-audit.md) and [context analysis](chapters/copyable-contexts.md) distinguish group alignment from the individual prediction weights. The subsequent [uniform discount](findings/F031.md) tested that distinction directly.

[Repeat-only shuffling](findings/F029.md) kept all unseen weights intact but lost almost all the conditional identity advantage. R improved markedly on later mentions of repeated words where targeted C barely improved. See [matched contexts](chapters/repeat-examples.md), [format and distance](chapters/repeat-distance.md) and [paired results](evidence/EV031.md). Targeting matters on seed 42. The mechanism may involve copy support, difficulty or both.

[Seed 43](findings/F028.md) replicated the identity gain. C with fixed copying essentially tied A with the same rule. [Matched scoring](chapters/matched-readouts.md) shows that the cost concentrates on tokens receiving a positive copy vote.

### Reading the qualitative analyses

The [passage panel](chapters/copy-panel.md) counts token IDs in a row. The [training passages](chapters/training-passages.md) use capitalization as a rough proxy. On unanimous votes the exploratory C minus D penalty was 2.49 nats per name-like target versus 0.12 for grammar. Neither class is a verified linguistic label. The [word analysis](chapters/copy-errors.md) groups exact multi-piece words within rows. On repeats A and D improved markedly while C barely changed. [Article reconstruction](chapters/local-novelty.md) and [first mentions](chapters/first-mention-errors.md) distinguish article-first tokens from repeats hidden by row boundaries. Raw C saved 0.01117 and 0.01098 BPB respectively versus A. These are exploratory partitions of ordinary loss. Do not pool word and token groups or interpret them as conditional accuracy.

[Targeted gradient weighting](findings/F027.md) reproduced the unseen identity advantage on seed 42 without copying at inference. The shuffled control lost it. The plain decoder lost more on seen tokens than it gained on absent tokens. This supports a training signal explanation while leaving the exact mechanism of joint training open.

[Conditional scoring](findings/F026.md) rejects the redistribution forecast. Over 92% of the absent-target gain on each seed came from identifying the token among locally absent candidates. The decoder changed, but why remains unresolved.

[Full frozen calibration](findings/F025.md) recovers about half the joint advantage and wins on seen tokens. The joint model wins overall through better predictions on absent targets. [Conditional scoring](findings/F026.md) later attributed most of that saving to choosing among the locally absent candidates.

[Independent initialization](findings/F024.md) reproduced the joint advantage and the absent-target improvement. The gate directly penalizes absent tokens on both decoders. This makes changes in the underlying decoder worth investigating. The two runs share data and validation.

[Joint copying](findings/F023.md) reached 1.278022 BPB on seed 42. The joint model relies on copying, yet it also improved on targets outside its visible history relative to ordinary training with fixed copying. This suggests a change in how the decoder distributes probability. The subsequent [replication](findings/F024.md) and [stronger frozen gate](findings/F025.md) narrowed the possible explanations.

The [original strategy review](reflections/R001.md) prompted a [late replay comparison](findings/F021.md) at the benchmark model size. Fresh text won by 0.004635 BPB. Replaying a subset of prior rows once retained 94.35% of the gain from the fork without drawing new rows. Both gains include cooldown, so this ratio cannot be interpreted as the value of an individual repeated byte. The [earlier strategy](reflections/R002.md) proposed changing how widely to distribute repeats.

The [literature review](chapters/opportunities.md) suggested testing copying on saved weights. The [fixed suffix rule](findings/F022.md) reduced seed 42 loss to 1.295778 BPB and seed 43 loss to 1.311414. Shuffling which tokens followed matching phrases erased the gain. This is a compression improvement with additional inference work. The [training question](questions/Q008.md) remains open. Any trained mechanism must be compared against the ordinary model with this inexpensive rule already attached.

## The endpoint matters

The historical schedule was still running at its peak learning rate when it first recorded 1.25 BPB or better. We retrained the 26.75M-parameter model and compared schedules at exactly 105,960,372 bytes. The [full-rate endpoint and cooldown](findings/F008.md) scored 1.3505 and 1.3127 BPB. Changing how training ends closed 37.6% of the measured gap to the milestone. Both branches read identical text.

[Weight averaging](findings/F009.md) gives a useful cross-check. The average of six late full-rate snapshots scored 1.3169 BPB, near the raw cooldown. Averaging the cooldown snapshots hurt performance. This makes the choice of checkpoint part of the experimental design. A data intervention tested against a weaker endpoint might receive credit for an optimization effect.

There are two different costs to track. A reader can see the same passage twice or read two distinct passages. Both choices spend the same number of scored bytes if the passages have equal length. Only one introduces new text. Repetition can save distinct data without saving training work.

## Familiarity and transfer

A 1.51M-parameter Transformer read 1024 WikiText-103 rows and then either repeated them in a different order or read 1024 fresh rows matched for length. In the [pilot](findings/F002.md), the result on unseen articles changed direction across seeds. Even before treatment, the two runs had started to diverge numerically. We therefore branched directly from identical model and optimizer states and repeated the fresh branch to estimate numerical variation.

In [six shared-state comparisons](findings/F005.md), a second pass gave 96.4% of the validation improvement achieved with fresh text on average. Fresh text won narrowly in every comparison. Replay lowered loss on familiar passages by much more. Exposure to the same material can still teach something transferable, even as the model becomes especially good at predicting familiar text.

## What might explain the difference?

The fresh advantage was larger for [targets seen infrequently in the original sample](findings/F006.md). Frequency here is a property of a sample. If a token happened to appear unusually few times, repeating the sample preserves that accident. New text can correct it. Even a [model that counts tokens without using context](findings/F004.md) shows this effect. A separate definition of rarity helps distinguish these explanations.

## Relation to the milestone

The [historical budget audit](findings/F001.md) places the last eligible full update at 3251 in the original order. The original run had no validation score there. The new control supplies a measurement from a separate run. The small-model studies measure the marginal value of new rows under equal work. They do not reach the 1.25 BPB target or show that the same score can be reached with half as many presentations.

The [comparison protocol](../experiments/milestone.md) isolates the effect of ending the learning-rate schedule earlier before attributing any gain to a data intervention. A future study should also distinguish [uniform replay from repeatedly sampling a small subset](findings/F003.md).

## How long does replay remain useful?

In a [separate four-pass study](findings/F007.md) using 512 rows per block, validation improved at every pass for all four seeds. The cost of choosing repetition over fresh text increased from 0.0056 BPB at the second block to 0.0178 at the fourth. At the fourth block, defining rarity on independent rows reduced the apparent rare-versus-common difference by about three quarters, though the remaining contrast still favored fresh text more for rare targets.

For now, the evidence supports using a second pass when distinct data is scarce. When fresh data is already available at the same cost, these trials favor fresh text. The late trial agrees on direction. Its different model size, data selection and schedule prevent attributing any change in the gap to timing alone.

## Why might cooling down help?

[A single abrupt drop](findings/F010.md) with the same sum of learning rates reached 1.3298 BPB. The gradual schedule did better. Something beyond the average rate mattered. The two schedules also end at different rates, so this comparison cannot isolate the path from the final rate.

[Confidence adjustment](findings/F011.md) left the gain intact. The cooldown improved 523 of 525 validation rows and raised top-one accuracy from 33.78% to 35.28%. It changed token rankings. A uniform change in confidence alone cannot do that.

The cooldown endpoint came [close to historical step 4000](findings/F012.md). We cannot infer a precise byte saving from the checkpoint grid. A [new controlled comparison](findings/F014.md) holds both the last rate and the sum fixed. Linear still beats an abrupt drop by 0.01309 BPB on the same prefix. This moves the explanation toward the timing of the changes. It leaves optimizer adaptation and the duration at low rates entangled.

A [published annealing model](findings/F015.md) gives us a sharper question. Does the benefit of a rate decrease continue to accumulate just as strongly after the optimizer has slowed down? The simple model favored the abrupt drop. Discounting the response at low rates gave the observed ordering. That first check was retrospective. In a [prospective two-drop test](findings/F019.md), linear again won, by 0.002971 BPB. Both comparisons use the same starting model. The [independent initialization](findings/F020.md) repeated the two-drop comparison. Linear won by 0.003382 BPB on seed 44. This strengthens the directional prediction at fixed data order.

The [unweighted response](theories/T001.md) and [rate-weighted response](theories/T002.md) make opposite predictions for the matched two-drop path. These records formalize existing reasoning after the runs. The frozen forecasts in E015 and E017 are the prospective record. The [initial sign check](annotations/A001.md), [first two-drop test](annotations/A002.md) and [replication](annotations/A003.md) now link the results to those theories. The ordering replicated across two initializations with the same data order. Neither test establishes how large a gain the equation predicts.

## What the literature changes

The [field map](field.md) separates whole-corpus replay, concentrated repetition and targeted mixtures. Our early replay result applies to the first setting. It does not imply a universal safe number of repeats.

The [original averaging result](findings/F009.md) and [intermediate blend proposal](findings/F013.md) led to a [two-seed test](findings/F016.md). The prescribed halfway blend changed sign across initializations. The shorter halfway blend helped slightly on both, below the practical threshold. Keep the final weights after linear cooldown as our comparison point.

## Why can two averages differ?

Suppose we want to know whether an average suffers because its weights are too old. Give one model half its weight from a long average and half from the final model. Give the other all its weight from a window half as long. Both have mean age 125 updates. The [first option won on both seeds](findings/F017.md). That tells us something about how to avoid a poor choice of average, even though neither option beat the raw model by a useful margin.

On the second seed we separately matched the learning rates accumulated since the snapshots and the [distance moved in parameter space](findings/F018.md). Neither match eliminated the gap. These checks change one constraint at a time. They leave the direction of movement and distribution of weights as candidates for explanation.

The milestone remains open. With the original order, raw linear scores were 1.312699, 1.330483 and 1.323595 BPB for seeds 42, 43 and 44 at the same byte count. These initializations differ more than the first seed's controlled schedule gap. Pair every future intervention with its own baseline before pooling results.

The [native PyTorch pairs](findings/F032.md) reinforce the need for paired baselines. [Imported continuations](findings/F033.md) closely reproduced historical scores. [Selective weighting](findings/F034.md) improved absent identity while hurting total compression.

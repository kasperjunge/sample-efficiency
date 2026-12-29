# What could beat 1.278 bits per byte?

28 December 2026 · [Goal](../goal.md) · [Research strategy](strategy-reset.md) · [Field map and searches](../field.md) · [Next actions](../agenda.md)

**Start by changing how the model learns from a batch.** The most interesting result would be an ordinary decoder that catches our jointly trained copying model after both get better updates. That would change what we think the copy mechanism buys us. A joint model that pulls farther ahead would give us a stronger foundation for the architecture experiments.

This investigation added **56 source records** to the 37 already in the book. They include papers, preprints, a technical write-up and an implementation report. We read selected methods, results and limitations, revisited earlier sources and searched for reversals. This is a targeted review with no new training or evaluation. No external study located matches our scored bytes, compute, tokenizer, row resets and learned gate. All local forecasts below are judgments to be registered before testing.

## The gap we need to explain

[Our best model B](../findings/F024.md) has two ways to predict a token. The decoder scores the vocabulary. A learned gate can give some probability to continuations of matching phrases already visible in the same row. The strongest comparison for the joint training effect gives the ordinary decoder A the same suffix rule with a fixed 5% mixture. Both saw the same 105,960,372 scored training bytes. These launches used the same data order and validation articles.

| Initialization | A raw | A with fixed copying | B jointly trained | B needs to save to reach 1.25 |
|---|---:|---:|---:|---:|
| [42](../evidence/EV025.md) | 1.312706 | 1.295778 | 1.278022 | 0.028022 BPB |
| [43](../evidence/EV026.md) | 1.330483 | 1.311414 | 1.285140 | 0.035140 BPB |

At 1,085,549 validation content bytes and 268,800 targets, the smaller gap is about **30,419 bits**, or **0.0784 nats per target**. Seed 43 needs about 38,146 bits. These use the rounded scores. A 0.003 BPB improvement saves about 3,257 bits. That is a useful screening threshold and only a tenth of the first gap. We should expect to need complementary improvements. Do not add two forecasts without testing the combination.

The important tension is between **where the model improves** and **whether it improves overall**. In [conditional scoring](../findings/F026.md) the joint decoder improved at distinguishing among tokens absent from the visible row. [A simple discount](../findings/F031.md) reproduced most of a related conditional gain on one seed while losing overall. Moreover, [53.2%](local-novelty.md) of locally absent targets had already appeared in the article. The strongest learning claim we have is that joint training changes the decoder in a useful way under this evaluation. We still have little evidence about transfer to different texts.

## Three experiments in priority order

### 1. Test the optimizer against both decoders

[Question](../questions/Q010.md) · [Prediction](../hypotheses/H007.md) · [Cost derivation and controls](survey-architecture.md)

The closest study by exposure trained two small language models on 20.48M predictions. [Akhtar et al., Tables 4–5](https://arxiv.org/pdf/2610.21555#page=12) found a substantial equal-data advantage for Muon over a tuned AdamW. The time comparison reversed on their implementation. [Wen et al.](../literature/L039.md) also show how tuning and cooldown can change an optimizer ranking. Our 26.63M predictions and 26.75M parameters make the cost of slow initial learning particularly important.

Change how we update the attention and feed-forward matrices. Muon uses the shape of the whole matrix update. AdamW adjusts individual entries. Keep the shared embedding, gate and normalization on the original update path. First compare new joint Bₘ with the existing joint B, then new ordinary Aₘ with A. Read Aₘ raw and with the fixed suffix rule. Run the ordinary comparison even if Bₘ is flat, provided the implementation and budget pass. A gain limited to the ordinary model is precisely the challenge this design seeks.

**Forecast.** Biggest upside and biggest implementation risk. I expect the joint model to save more than 0.003 BPB and retain a benefit from joint training. Confidence is low. If the optimized ordinary model with fixed copying comes within 0.003 of optimized B, move the simpler model to the front of the next comparison. If both improve and their gap holds, test the next mechanism on the stronger baseline. Stop this recipe if neither arm clears the threshold. Only claim an optimizer-family advantage after equal tuning effort, a momentum control and replication.

**Feasibility.** Five inner matrix iterations add an estimated 20.8% to the dense matrix arithmetic per step. No new input bytes, parameters or inference work. The memory traffic and M4 time cost are unknown. Measure them first. If it cannot fit, move to experiment 2.

### 2. Let attention recognize short phrases immediately

[Question](../questions/Q011.md) · [Prediction](../hypotheses/H008.md) · [Implementation sketch](survey-architecture.md)

“New York City” and “Kansas City” end in the same word. Give attention a cheap way to tell them apart from its first layer. Let each projected channel mix its current value with the preceding two, within the row. This adds 24,576 coefficients and no labels. [Primer](../literature/L045.md) and a [recent location sweep](../literature/L046.md) agree on a useful place to intervene. The larger study selected among many alternatives, and some placements were harmful.

**Forecast.** I lean toward a modest win, with less confidence it clears 0.003 than for the optimizer. Compare against B and an equal-parameter current-only filter. Look for savings on first-mention fragments even with the copy gate disabled. If the current-only filter matches the local version, drop the adjacency explanation. If it helps only on visible repeats, keep the engineering result but revise the proposed mechanism. Require the total BPB screen before investigating more placements. This adds memory traffic during training and a small state during generation.

### 3. Let four predictions teach one representation

[Question](../questions/Q012.md) · [Prediction](../hypotheses/H009.md) · [Causal alignment and gradient control](survey-supervision.md)

Summarize every four completed input tokens. Run a small causal predictor at that slower rate and share its output across the next four predictions. A good summary might carry the topic or grammatical expectations while the existing suffix rule handles exact names. No future token may enter the summary. All supervision comes from the same next-token predictions. [ContextLM](../literature/L121.md) beat a larger ordinary baseline. A [same-corpus multiscale test](../literature/L122.md) gave mixed results as depth changed.

**Forecast.** Small, uncertain benefit concentrated on locally absent tokens. The specialist review's 0.002–0.006 BPB range straddles the common 0.003 screen. Use the common threshold to spend the next seed. A mean-pooled branch must beat an equally expensive branch reading only the last token before we credit pooling. If it does, keep the forward calculation fixed and vary how many predictions send gradient directly to the summary. A tie would weaken the idea that multiple feedback signals are the key. Compare extra capacity with an ordinary extra block and account for the difference in work. This branch adds about 2.82M parameters and remains active during inference.

## What moved down the list

| Direction | Strongest attraction | What changed the decision |
|---|---|---|
| [Residual prediction and retrieval](survey-residual.md) | An index of old training passages can suggest a word when it first appears in a new article. | [COUNT](../literature/L103.md) used statistics over the full corpus and large tables. [A fixed-model sweep](../literature/L107.md) lost about 95% of the largest hint benefit when the index shrank from 37B to 75M tokens. Even the smaller index exceeds our stream. Screen a bounded table on both saved B models before considering fresh training. |
| [Independent future targets](survey-supervision.md) | A [positive WikiText-103 study](../literature/L126.md) saw a large gain on a word-level model. | The same family lost on WikiText-2 under changed conditions. [Subword](../literature/L124.md) and [small-model](../literature/L125.md) comparisons gave counterexamples. Extra vocabulary projections are expensive. Try shared feedback first. |
| [Staged context and data organization](survey-organization.md) | [Shortformer](../literature/L141.md) gained from short initial contexts on WikiText-103. | 205 epochs and a 3,072-token final context differ sharply from our partial pass and 512. The best low-cost fallback is to shorten only decoder attention for the first 813 updates, retaining every target and all legal copy votes. Compare with the same number of short updates dispersed over time. |
| [Filtering, replay and weighting](survey-organization.md) | Repetition and hard examples can be useful under some constraints. | [Fresh rows won locally](../findings/F021.md). Filtering can spend an extra scoring pass or force reuse. Our most recent weighting wins were confined to a diagnostic. |
| [Increasing output rank or changing tokenization](survey-architecture.md) | The [byte-level pointer result](https://arxiv.org/pdf/2610.19247#page=31) suggests copying may depend on the vocabulary. | It also changed the amount of text per context. [An intervention confined to backpropagation](../literature/L049.md) found much less damage than restricting the prediction head too. The gradient explanation alone is too weak to choose a new tokenizer or head. |

## How we decide

1. **Keep the task fixed.** Use the [milestone protocol](../../experiments/milestone.md), the same ordered 52,016 rows, same tokenizer and 512-target evaluation resets. Never inspect test data during selection. Count repeated, unique and auxiliary exposures. Include optimizer, feature construction and all training operations under the historical ceiling. Report development, evaluation, elapsed time, memory and inference cost separately. Compare against a stronger alternative at similar work before crediting a mechanism for a win that spends extra compute.
2. **Freeze the comparison before the first score.** For proposals here, screen for a strictly greater than 0.003 BPB saving over the paired control on seed 42. Replicate on 43 and report both differences. A smaller positive repeat supports the direction. Reserve a practically replicated claim for two gains above 0.003. A win on seed 43 alone need not beat the 1.278022 record. Absolute 1.25 and the resource caps define the exploratory milestone.
3. **Measure learning speed directly.** Propose validation at updates 2,601, 2,800, 3,000, 3,100, 3,200 and 3,251, with actual cumulative scored bytes. Predeclare thresholds 1.35, 1.32, 1.30, 1.28 and 1.25. Record the last observed miss before the first observed hit, left-censor a hit at the first observation and mark misses through the endpoint. A sampled crossing can reverse. Use the same grid on new controls, since historical checkpoints alone cannot establish bytes saved. Keep the final update primary. Stream metrics to avoid saving six checkpoints.
4. **Try to break each explanation.** Split savings into supported repeats, other visible targets, earlier article mentions hidden by row cuts and article-first targets. Report paired article sensitivity across all 60 articles. Flag exact training overlap separately before claiming generalization to new material. An improved average on these repeatedly examined articles is exploratory.
5. **Leave the goal alone.** The literature reinforces the need to distinguish evidence of learning from a better readout. It offers no reason to revise G001. The next decision is an experimental resource allocation. No new training window, storage extension, test access or goal change is implied by this survey.

# Would copying still win against a stronger learner?

28 December 2026 · [Synthesis](survey.md) · [Approved goal](../goal.md) · [Evaluation rules](../../experiments/milestone.md)

The best reason to revisit optimization comes from this project. Fitting the cooldown to our budget saved [0.0378 BPB](../findings/F008.md) on seed 42. The subsequent change from the ordinary model to joint copying saved [0.0347](../evidence/EV025.md). Those are different comparisons. Together they show why it is worth spending an experiment on how the ordinary model learns. At 26,632,192 predictions for 26,747,392 parameters the first few thousand updates dominate the entire measurement.

## The closest evidence by number of predictions

[Akhtar et al.](../literature/L038.md) compared a hybrid optimizer against AdamW on FineWeb-Edu. Both language models saw 20.48M training predictions. There was a common search allowance of 23 configurations per method on one development seed, then five paired seeds. Their Table 4 separates three questions.

| Relative improvement over AdamW | 17.66M | 33.57M |
|---|---:|---:|
| Area under validation loss against tokens | 3.25% | 4.46% |
| Test loss after the same training tokens | 4.77% | 7.01% |
| Validation loss after the same time | −3.56% | −0.73% |

Positive favors Muon. The equal-time interval for 33.57M includes zero. The endpoints use different evaluation splits. A fixed-step loss reduction, average learning curve and time to solution answer different questions. Do not multiply our BPB by a percentage in this table.

Our rows are longer (512 vs 256), targets per update twice as numerous, corpus narrower, and about 84% of our parameters are hidden matrices vs 27% and 42%. Theirs use GELU, GPT-2 tokenization and cosine decay. Their A100 implementations spent over half their Muon training time inside the optimizer. We have no corresponding M4 timings. [Essential AI](../literature/L040.md) explain why larger batches amortize those operations. [Wen et al.](../literature/L039.md) find smaller gains against stronger baselines and changes in optimizer ranking during decay. At limited unique data, [BabySteps](../literature/L044.md) found optimization and learning-rate selection more valuable than several data and teacher interventions. Their task scores and validation losses favored different configurations.

### What can fit on the M4?

This is a calculation from the existing shapes, not a timing run. The [training recipe](../../experiments/schedule/build_gate.py) uses eight layers and four microbatches of four rows. Count a multiply and add as two operations. With the tied readout counted once, dense linear training costs approximately 6 × 26,738,688 × 8,192 = **1.314 trillion FLOPs per update**. That is about 4.27 × 10¹⁵ FLOPs at 3,251 updates versus 8.54 × 10¹⁵ at [the historical 6,500](../evidence/EV001.md).

For the Muon estimate, take each matrix with smaller dimension s and larger dimension l. Build G = XXᵀ on the short axis, combine G and G², then multiply by X. One quintic iteration costs approximately 4s²l + 2s³ FLOPs. The dimensions per layer are 512 × {768, 512, 2816, 1408} for fused QKV, attention output, fused gate/up and down projection. Sum over eight layers and five iterations **once per optimizer update**. This adds 273.8 billion FLOPs per update, about 20.8% of the dense estimate or 0.89 × 10¹⁵ operations per run. Splitting fused projections, or applying the optimizer to each microbatch, changes this calculation.

These estimates omit attention products, normalization, activation, reductions, copy logic, elementwise optimizer work and memory traffic. The actual run must still account for those, evaluation, development runs and any extra data access. Check numerical stability against a tiny reference, check routing and clipping, measure warmed-up complete updates with synchronization, and project time, disk and operations **before** a full run. Work that might fit the compute ceiling can still exceed an elapsed-time allowance.

### A control that could overturn our interpretation

Use identical initial weights, ordered rows, clipping, warmup and cooldown within seed. A is the ordinary decoder. B is the decoder and learned suffix mixture trained together. M changes only hidden matrix optimization in either architecture. Keep tied input/output weights, RMS scales and the copy gate on their original AdamW path. A concrete starting recipe uses Nesterov momentum 0.95 and five normalized quintic iterations, then the [Moonlight shape correction](../literature/L041.md) 0.2√max(rows, columns) under the existing rate and decay schedule. This combines published choices and is a new local proposal. Use one fixed recipe per optimizer in the screen. A positive result needs symmetric rate checks before attributing it to the matrix transformation.

| | Original updates | Hybrid matrix updates |
|---|---|---|
| Ordinary, read raw and with the same 5% rule | A | Aₘ |
| Joint, read learned, fixed and disabled | B | Bₘ |

Read this as a factorial design. Define the joint advantage as **loss(A fixed) − loss(B learned)**. Compute the same contrast for M. Their difference estimates the interaction. A strong Aₘ could erase the case for training a gate even if Bₘ sets a record. If both improve similarly and the joint advantage persists, the two interventions look complementary. If only Bₘ gains, investigate coupling between the optimizer and the learned mixture. Keep raw Aₘ in the report. Disabling a trained gate is a diagnostic of reliance, never an ordinary-model control. Replay all four cells under a common build for a confirmatory claim. Existing A and B are useful to screen the new arms if provenance checks pass.

A Nesterov Adam control would separate some of the momentum effect. The [small-batch](../literature/L042.md) and [batch warmup](../literature/L043.md) results suggest another inexpensive idea if Muon throughput is untenable. Training with fewer rows per update changes update count, clipping, moment half-lives and decay. It needs its own study. A naïve change from 16 to four rows would make four times as many optimizer steps. [Embedding-rate transfer](../literature/L056.md) also has a tied-weight caveat here.

## A local architecture that needs no auxiliary labels

Suppose the text contains “New York City” and “Kansas City”. A single first-layer key for “City” has little information about which phrase it completes. Allow every channel in the query, key and value projections to read its own current and previous two outputs **before** rotation and attention. It can index the phrase even on first occurrence. Predicting a subsequent word can then use that phrase anywhere in the visible row. No phrase dictionary is needed.

[Primer](../literature/L045.md) found this location useful alongside an activation change. [Tian et al.](../literature/L046.md) tested locations separately in Qwen3. The residual three-tap variant achieved 12.79 vs 13.42 WikiText-103 perplexity. A placement within the attention residual path scored 14.31, and adding a second convolution did worse than the preferred single location. The closest architectural features are GQA, RoPE and SwiGLU. The least comparable features are model size, FineWeb training, batch size, context and the large design search. Selection on WikiText weakens this comparison.

**Local test.** Add a residual depthwise three-tap filter plus bias to the fused 768 channels of each layer. That is 8 × 768 × 4 = **24,576** coefficients, about 0.092% of B. Use small random initialization on a separate random stream. Pad with zeros inside each row. Run a prefix invariance check including the first two positions. A matched control feeds the current projection to all three taps, with the same initial kernel weights and bias, and runs all three products. This controls parameter storage and nominal work, but the control collapses algebraically to a channel scale and offset. A distant-lag control (0, 8, 16) could distinguish short adjacency from any added context if both tests win. Count extra training bandwidth and two cached projections per layer at generation.

Predict a benefit on first occurrences of words assembled from multiple pieces as well as ordinary next-token loss, including with the gate disabled. A gain limited to suffix repeats would undermine the proposed compositional explanation. The original C analysis found [new fragments](first-mention-errors.md) improved mainly when completing moderately rare words. That was a different model and a retrospective partition.

[RecursiveGPT](../literature/L047.md) is a more expensive alternative. The closest model by parameter count used ten epochs, factorized embeddings and repeated computation per token. Direct depth expansion would also spend part of the historical compute margin. A deep or recurrent win must clear a compute-matched ordinary depth control. Neither is the cleanest first way to test an inductive bias.

## Does the copy result imply a new pathway for learning?

There are observations for and against that reading.

* [Copy-Paste Language Models](https://arxiv.org/pdf/2610.19247#page=30) reports an improvement of 0.031 nats per token with the full learned pointer and 0.008 when its path back to the backbone was cut. The paper also reports improvements outside its training domain for several architectures. A universal dismissal of copying as a Wikipedia artifact is hard to sustain. Its pointer and mixture differ from our deterministic retrieval plus one scalar gate.
* [The byte intervention](https://arxiv.org/pdf/2610.19247#page=31) found 0.997 BPB for vanilla and 0.998 or 0.999 with copying. Representation, byte span per context, vocabulary, total parameters and effective text all changed. It is an important failure of broad transfer and a weak isolation of output rank. [Vocabulary scaling](../literature/L054.md) shows why even standard tokenizer changes interact with compute.
* [A rank study](../literature/L048.md) restricted prediction and gradient rank together. [A direct challenge](../literature/L049.md) held the forward head and its own parameter update intact. On a small WikiText-2 model with our vocabulary size, the half-rank backward-only penalty was roughly one third of the penalty from factorizing the prediction head. After excluding the development seed only the difference between interventions was clearly resolved. Extra return paths failed to reliably beat a tuned baseline. This puts a high burden of proof on claims about unused gradients.
* [A tied-embedding study](../literature/L050.md) changed embedding geometry without a clear downstream win. [Saturation evidence](../literature/L055.md) concerns late training after much heavier data exposure. [Context partitions](../literature/L051.md) offer another reason a pointer can help simply by changing which distributions are easy to express.

Our own [gradient analysis](copy-gradient-literature.md) separates posterior weighting from the gate update. The [teacher-free intervention](../findings/F031.md) recovers much of a narrow conditional effect and loses overall. It follows that reproducing the conditional effect is an insufficient design criterion. We still lack the comparison that asks whether copying remains helpful after optimizing the ordinary learner more effectively.

## What would justify transfer language?

Freeze full validation scoring. Partition the saved paired losses by article-first, earlier-but-hidden and visible occurrences, then by positive suffix support and train frequency. Use the same masks for every arm. Report each group's share of the total BPB change and its mean per target. The [local reconstruction](local-novelty.md) found 74,213 of 139,510 absent targets had occurred earlier in the article. [Cache experiments](../literature/L052.md) independently show why distant repeats and truly unavailable words behave differently.

Before claiming gains on new text, flag validation targets ending an exact 50-token training match using only the actual scored rows, without joining shuffled rows. Report the first 49 positions separately when a within-row check cannot classify them. Treat this as a conservative sensitivity analysis. [Lee et al.](../literature/L053.md) measured other corpora, including Wiki-40B. No local contamination rate is known. A row-based audit misses spanning and fuzzy matches. The frozen tokenizer was learned from the first 1,000 training articles, another source of shared exposure outside scored targets.

Inspect the paired leave-one-article-out range over the 60 validation articles, with the byte denominator recomputed for each omission. Require replication across initializations. A result driven by a few long articles, almost entirely by supported repeats or by exact overlap would weaken claims of generalization even if useful compression remains. Generalization to another corpus needs an independent frozen evaluation and a budget of its own.

**Scope.** Targeted searches of arXiv, web and ACL material. The [field map](../field.md) and linked records list queries, reading depth and limits. These are selectively read reports, several recent preprints. No model was trained, rescored or timed here. No claim of priority or direct external replication.

# What can we learn from a byte we already paid for?

Research review, 28 December 2026. [Starting intuitions](intuition.md) · [Field map](../field.md) · [Decision](../reflections/R003.md)

## Decision

Try a model that can point back to a useful word in its current passage. First measure whether our existing model leaves predictable repetitions unused. Separately test whether replay becomes more valuable when it changes the clues available to the learner. Defer a general-purpose combination of auxiliary loss, adaptive sampling and replay until we can identify the contribution of each.

The reason is specific to our goal. We have ample unused text and a tight limit on scored presentations. Many papers about limited data instead fix the number of unique tokens and spend additional compute on them. Those methods can be excellent solutions to a different constraint.

The [latest fresh arm](../findings/F021.md) is 0.061625 BPB above 1.25. On 1,085,549 validation content bytes that is roughly 66,900 bits to save. Closing just the observed fresh versus replay gap would account for about 7.5% of that distance, and the fresh arm already enjoys that advantage. This comparison gives scale, not a ceiling on what selection could achieve. No examined paper demonstrated the milestone under our exact conditions.

## 1. A useful prior can be a small operation

Imagine the text introduces an unfamiliar place, then refers to it by name several sentences later. A learner could acquire a reusable operation for reproducing the name. It need not estimate a new high probability for that name everywhere. For example, after “The river flows through Velora … the town of”, pointing to the earlier occurrence may be easier than predicting the spelling from a vocabulary.

[Merity et al.](../literature/L012.md) paired vocabulary prediction with a pointer in the paper that introduced WikiText. [Godey and Artzi](../literature/L013.md) revisit this in transformers. In their Table 8 full-attention comparison, validation perplexity goes from 16.34 to 15.94 with a simple gate and 15.85 with their sink variant. Much of the gain is already present in the simple version. Their 135M model saw 20B tokens, about 148 per parameter. We have roughly one per parameter. This large difference could change whether the gate learns to work at all. Their throughput measurements use optimized kernels. Neither perplexity values nor runtime transfer directly.

Our trainer already computes a causal hidden state and applies a tied vocabulary projection. At each position, construct a second probability distribution over earlier input positions, including the current input and excluding the target. Sum probability across occurrences of each token ID. A gate mixes that distribution with the original vocabulary predictions. The gate must be allowed to decline to copy. During training only the mass assigned to the true next token is needed for the loss. Do not construct a position-by-position-by-vocabulary tensor.

[Grave et al.](../literature/L036.md) compare neural and frequency caches on WikiText. [Khandelwal et al.](../literature/L037.md) improve WikiText-103 by looking up similar contexts in a training datastore while leaving the model frozen. This makes the distinction concrete. A model can predict better without learning anything new during training. Keep the first diagnostic local to the 512-token window. A useful additional control is to weight already observed successors by cosine similarity between their preceding hidden state and the current state.

**My speculative extension.** Predict whether the useful operation is to reuse a token, continue a previously seen phrase or rely on general language knowledge. A cheap phrase rule matches the longest suffix of the current text seen earlier and votes for its already observed successor. Compare that with a plain recency cache. The difference tests whether matching a relation adds information beyond recent frequency. This combines familiar ideas. I have not established originality.

**Why this could disappoint.** [Sahin et al.](../literature/L014.md) find that abstraction can develop despite weaker copying. [Kawata et al.](../literature/L015.md) show how position shortcuts compete with induction on synthetic data. A better pointer may buy real compression without helping a model acquire reusable structure. Report the two outcomes separately.

## 2. Richer supervision depends on when it is applied

There is precedent on this very corpus. [Luo et al.](../literature/L020.md) report 18.3 versus 17.4 word perplexity for a large Transformer-XL comparison with phrase induction. The intervention combines several ideas. Our byte metric, vocabulary and scale differ.

[Gloeckle et al.](../literature/L016.md) report a reversal with scale on code. [Mahajan et al.](../literature/L017.md) provide the comparison I found most informative. At fixed compute in their 3B experiment, ordinary next-token prediction remains competitive with plentiful unique text. Around 20 epochs all tested future-aware objectives beat it on the two validation sets. This does not imply a threshold at 20 epochs on WikiText. It suggests looking for an interaction with repeated exposure.

[NextLat](../literature/L019.md) and [LightMTP](../literature/L018.md) offer cheaper ways to predict future representations. LightMTP's L16 comparison essentially ties plain next-token prediction on FineWeb-Edu perplexity. If we pursue this lead, start with a small projection to a detached future state within the same row. Keep next-token loss unchanged. Compare against a shuffled future state matched by position. Count auxiliary targets and additional computation explicitly. A representation target derived from the same bytes provides a different gradient, not new evidence about the world.

## 3. Consolidation should change what a learner must retrieve

[Chen et al.](../literature/L021.md) report a plain model reaching minimum loss at epoch 16 in their setup. [Xu et al.](../literature/L022.md) find a benefit from a masked-input objective beyond strong weight decay. [Lovelace et al.](../literature/L023.md) explicitly separate a small single-pass cost from reduced degradation on repeated data. These results fit together. An intervention can damage an informative first exposure yet help once exact recall becomes easy.

Our late replay result contains a trap. The 94.35% figure compares improvements from a common checkpoint. Both models cooled down. No untreated estimate isolates the contribution of consolidation. And the repeated rows appeared only twice.

**Higher-risk idea.** Give the learner another encounter with the same passage in which a familiar local cue is less useful but an earlier clue is intact. Picture “Velora lies beside the Nera … the river Nera” with the word “river” hidden on review. Can the model still use the earlier relation? [Yang et al.](../literature/L029.md) separate cue removal from prediction preservation in masked language modeling. Adapt that distinction causally. Use only earlier text for choosing cues. Modify inputs alone, preserve the original targets and clean evaluation. A changed input also affects later positions, so report loss by distance from the corruption.

The decisive comparison is a two-by-two design. Cross fresh or repeated rows with clean or perturbed inputs. Compare the improvement from perturbation on replay with that on fresh text. An equal gain suggests generic regularization. A larger replay gain supports a repetition-specific effect. Then compare targeted versus random cue removal at equal corruption rate. Use the same row sets within each pair. A fresh row might contain a familiar phrase, so quantify overlap as a diagnostic. Report the raw counts of missing and surviving clues. A single altered replay arm cannot answer this question.

The analogy with people is useful for designing the transfer test. [Butler et al.](../literature/L033.md) report better transfer when retrieval varies the examples. [Tran et al.](../literature/L034.md) find improved recall without better deduction. Neither establishes that perturbing text works in a transformer. Hold out new surface forms and new combinations separately from repeated passages.

## 4. What deserves another update?

[Mattar and Daw](../literature/L035.md) combine likely future need with the value of improving a decision. A practical analogue is to ask which update helps *another* passage. A difficult token could be noise. An easy frequent token could already be mastered. A forgotten fact could be important to that article alone.

[Fan and Jaggi](../literature/L025.md) estimate learnability with a proxy. Their 82M proxy and 124M learner illustrate the cost. [Rho-1](../literature/L026.md) uses a reference with knowledge of the desired distribution. [Learn, Focus, Review](../literature/L028.md) compares several baselines with different data and training budgets. Its headline ratios cannot be taken as a prediction of byte savings here. [Atreya et al.](../literature/L024.md) use per-example scheduling against uniform replay, but their main result concerns retention across a temporal change.

The strongest warning is [Helm et al.](../literature/L027.md), Table 9. Context weighting helps some long-context tasks while uniform weighting wins on PG19 perplexity. Reweighting can move performance toward a desired skill at the expense of our primary measure.

**A falsifiable route to adaptive review.** On a small model, compare candidate updates using the change in loss on separate training-only probe passages that share a pattern but use different names. Include unrelated probes. Match candidates on present loss, length and frequency. Compare the ranking with random selection, surprise alone and a cheap count-based coverage rule. If estimated transfer cannot rank future gains on a second untouched training probe pool, discard the selector. Never rank using validation. Count every scored probe, candidate pass, rollback and extra update. This is a mechanism study first. It is unlikely to fit the milestone without a much cheaper approximation.

## 5. What would count as reusable abstraction?

[Relational BabyLM](../literature/L030.md) suggests separating relationships from lexical content. [Veitsman et al.](../literature/L031.md) show why a lower loss after structural pretraining is insufficient evidence of linguistic transfer. [Thoughtful Prediction](../literature/L032.md) takes a more ambitious route by spending computation on reasoning while learning to compress text. Its continued training, reinforcement learning and model scale place it outside our immediate local test.

Use three separate probes. First, repeat an exact phrase. Second, permute names consistently within a passage while preserving the relationships. Third, require a continuation whose answer has not appeared verbatim. Keep token lengths, position and frequency comparable. Include a negative control that breaks the relevant relationship while preserving local word counts. A copying-only gain should concentrate on the first two. A transfer claim requires the third and sensitivity to the broken relationship. Constructed probes stay outside the milestone score.

## First decision with the saved model

1. Use the existing seed 42 raw cooldown checkpoint, then check the frozen rule on seed 43. Both have already informed research decisions. Treat this as exploratory validation. Keep the test split closed.
2. Before evaluating, freeze a simple recency distribution and a previous-suffix successor distribution. For example, start with a 5% mixture, recency half-life 64 positions, suffix lengths one through four, longest match first, uniform over matching successors. Fall back to the base model if no match exists. Include a shuffled association control. Reset at each row and article boundary. All choices must be functions of the visible prefix. Never use target membership to gate predictions.
3. Compute the net saving as the sum of log2(mixed probability / original probability) for content targets divided by the original content bytes. Separate the numerator into positive and negative contributions and into previously seen versus absent targets. Every absent target pays about 0.074 bits when a pure copy distribution gets 5% mass. This is why a good gate matters. Use a single shared denominator so contributions add up.
4. My proposed decision rule is a net gain of 0.003 BPB on both saved models for the same rule, plus an advantage over the shuffled control. This is a screening threshold chosen for practical value, not a significance test. A miss rejects this simple readout as a shortcut. It cannot rule out a jointly trained pointer. If the gross recoverable savings are tiny, move to cue variation.
5. If promising, compare a jointly trained pointer against an unchanged model, a parameter-matched generic projection and the frozen readout. Use identical ordered rows, schedule, initialization of shared tensors and training-byte cutoff. Measure actual overhead. Compare learning curves at fixed byte checkpoints, including a smaller budget. A frozen output change alone establishes a decoding gain. Evidence of a training benefit requires beating the frozen alternative. Check the vocabulary-only path and non-copy targets for transfer or regressions.

No new run was launched. These are design proposals. Freeze the actual method and prediction in a planned experiment before execution.

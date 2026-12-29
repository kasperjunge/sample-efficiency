# What would make us change direction?

**Follow-up.** [Consolidation](../findings/F031.md) and the separately authorized [literature investigation](survey.md) are complete. The original decision and pause below describe the earlier session. The [current handoff](../agenda.md) covers experimental priorities.

Kasper agreed to this strategy on 28 December 2026. [G001](../goal.md) stays in force. The allocation describes priorities across phases. Only consolidation is authorized for this session. Pause before searching or training anything beyond [E028](../experiments/E028.md).

## Why broaden the search

[Joint copying](../findings/F024.md) brought seed 42 from 1.312706 to 1.278022 validation bits per byte at 105,960,372 scored training bytes. It closed about 55% of the gap to 1.25. The advantage over a fixed suffix rule held on both seeds. That is the performance result to beat. The original 1.25 target and historical compute ceiling still apply.

The subsequent work answered a different question. [Conditional scoring](../findings/F026.md) showed that most of the gain on locally absent tokens came from choosing better among those tokens. [Selective weighting](../findings/F028.md) reproduced that ability while worsening overall compression. [Shuffling within repeats](../findings/F030.md) removed most of it. These results constrain explanations of training. They do not establish greater capacity, transfer to other domains, or fewer bytes to a fixed loss. A token can be new to the window and familiar from earlier in the article. The same validation set has informed many decisions.

The risk is spending the next several runs explaining a smaller and smaller component of the result while the best overall score stands still. Return to the original question of how to get more generalization from each training byte. Keep joint copying as the reference and an ingredient we can combine with other methods.

## Agreed allocation

1. **20% consolidation.** Replicate K on seed 42 and test the teacher-free 0.4 rule. Record negative and mixed results. Stop this line here even if the outcome suggests another ablation.
2. **30% exploration, pending review.** Seek explanations and alternatives that could overturn our current view. The search plan below is prospective. No searches were made for this chapter.
3. **50% new experiments, pending review.** Choose substantially different mechanisms with a credible path past 1.278. Rank proposals by expected improvement per training byte, compute including auxiliary work, feasibility on the M4, and information gained from a null result. Avoid spending this allocation on minor changes to the copying rule.

## Proposed literature investigation

| Question | Evidence to seek | What could change our choice |
|---|---|---|
| Is copying mainly exploiting WikiText repetition? | Comparisons across corpora, article boundaries, deduplication, context windows, vocabulary sizes, tied embeddings and stronger matched baselines | Gains that disappear after controlling for repetition or output capacity would lower confidence in transfer. |
| Can a cheap predictor handle predictable structure? | Residual language models, n-gram and local predictors, mixtures and training-only shortcuts. Separate effects of the training signal from extra inference work. | Prefer a simpler predictor if it matches learned copying at the same end-to-end cost. Look for failure on novel material. |
| Can each passage supply more useful supervision? | Multi-token prediction, intermediate targets and auxiliary objectives. Check parameter and compute controls, target leakage and negative results. | Extra heads must repay their cost on ordinary next-token prediction, especially in small models. |
| Does arranging the same text differently help more? | Document-aware packing, variable context, spacing, curricula, replay, and evidence for emphasizing difficult or context-dependent tokens instead of discounting them. | A no-architecture intervention winning at equal presentations and compute would be a strong candidate. |

For each family, look for the closest primary study, a contrary or null result, and a synthesis opportunity. Record corpus, scale, unique versus repeated bytes, teacher costs, train and inference compute, controls, uncertainty and applicability. Compare against both an ordinary baseline and the strongest affordable readout. Avoid converting perplexity across tokenizers without byte counts. Deliver a shortlist of two or three distinct tests with a causal contrast, forecast and stopping condition for each.

For later experiments, consider recording the first observed crossing of several common loss thresholds at predeclared byte checkpoints. Keep the final score at the existing budget as the primary endpoint. Report missed crossings and checkpoint resolution. Do not equate an endpoint improvement with a measured horizontal shift of the learning curve.

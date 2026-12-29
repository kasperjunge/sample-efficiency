# Is targeted weighting the same signal as joint copying?

Exploratory analysis and literature synthesis, 28 December 2026. No new experiments, and no E025 outputs were inspected. The originality judgments below are provisional and hold only within the searches listed. [Conditional scoring](../findings/F026.md) · [Targeted weighting](../findings/F027.md) · [Training question](../questions/Q008.md) · [Field map](../field.md)

## Summary

The searches found no public precedent with our exact design. That design weights an ordinary decoder-only LM's token loss by a detached copy-mixture responsibility, uses a frozen teacher in training and removes copying at inference, and scores top-one accuracy among locally absent candidates. The closest published work is a classification debiasing method, a gated copy head for language models, and seen/unseen token selection in summarization. The closest copy-head study ([Godey and Artzi](../literature/L013.md)) credits most of the joint gain to a second gradient path into the backbone, not to reweighting the generator. That is the main contrary evidence to the reading of [F027](../findings/F027.md) as having found *the* mechanism of joint training.

## Two signals inside joint training

The E020 joint objective is −log m, where m = (1−g)p + g·q. Here p is the decoder probability of the label, q is the fixed suffix vote, and g = σ(u·[z, features] − 2.944)·[match]. It is built in [build_gate.py](../../experiments/schedule/build_gate.py). The gate reads the normalized decoder state z without a stop-gradient. Differentiating the loss splits the gradient reaching the decoder into two terms:

1. **Decoder posterior weighting.** With respect to the decoder logits, the gradient is w·(softmax − one-hot), where w = (1−g)p/m. This is the generator's posterior responsibility, the standard mixture-model or EM result. E024's C weight p/(p + g·q/(1−g)) is algebraically the same w ([E024](../experiments/E024.md)). It is evaluated with a frozen teacher gate and detached student p, and averaged without renormalization ([EV029](../evidence/EV029.md)).
2. **Joint gate gradient.** At matched positions, a second term (p − q)/m · σ(1−σ) · u_z flows into z. It is rank one per position, with a direction fixed by the learned gate vector u_z. C lacks this term entirely.

C therefore differs from B in two ways: the weights come from a teacher rather than evolving online, and the gate gradient term is missing. The [shuffle control](../evidence/EV029.md) shows that the *assignment* of the weights matters. It cannot tell whether the gate gradient term also contributes to B. C's identity contribution of 0.805842 is close to B's 0.806159, but C's seen-token cost of 0.050878 BPB has no counterpart in B. That cost is consistent with the gate gradient or the online weights mattering for seen tokens.

## Sources checked

The relevant passages of each primary PDF were read unless marked otherwise.

| Source | Passage checked | Relation to our design |
|---|---|---|
| Godey and Artzi 2026, [arXiv:2610.19247](https://arxiv.org/abs/2610.19247) ([L013](../literature/L013.md)) | Eq. 5 and 7 gated mixture. Appendix H.1, Table 15: stopping the copy head's gradient into the backbone keeps −0.008 of −0.031 nats, about 25%, single seed. Section 4.1 and H.1 attribute most of the gain to "a second gradient pathway". Appendix G.1, Fig. 14: lower NLL and higher top-one accuracy in every copy-gate bin, including near zero. | **Closest analogue, partly contrary.** It supports a training effect that reaches non-copied tokens. It explains that effect through backbone gradient from a learned pointer, not through reweighting. Its bins are by gate value, not by local absence. It never scores the LM head alone with copying removed. Its pointer path is much wider than our scalar gate's rank-one path. |
| Clark, Yatskar and Zettlemoyer 2019, [arXiv:1909.03683](https://arxiv.org/abs/1909.03683) | Section 3.2.2: ensemble with a frozen bias-only model, "during evaluation f is used alone". Section 4.1: reweighting baseline with weight 1−b_iy. Section 5.6: reweighting "relatively ineffective" except on HANS. Out-of-domain gains "usually" cost in-domain accuracy. The ensemble "effectively reduces the amount of training data". | **Closest structure** (frozen shortcut model, removed at test). It is a classification product of experts, not an additive LM mixture. It is contrary on whether reweighting alone suffices. Its in-domain cost parallels C's cost on seen tokens. |
| Nam et al. 2020, [arXiv:2007.02561](https://arxiv.org/abs/2007.02561) | Weight W = CE_B/(CE_B + CE_D) on p. 4. | A relative-difficulty weight with a form close to w. It is computed on losses and used for image classification. |
| Merity et al. 2016, [arXiv:1609.07843](https://arxiv.org/abs/1609.07843) ([L012](../literature/L012.md)) | Section 2.6, Eq. 9 pointer loss. Section 6.1, Fig. 4: gains largest on rare words but present on frequent ones, possibly through "the pointer supervision signal improving the RNN by allowing gradients to flow". | An early version of the training-effect hypothesis. It never removes the pointer at evaluation. |
| Song et al. 2020, [arXiv:1911.10390](https://arxiv.org/abs/1911.10390) | Section 3, Eq. 3–4: Bernoulli selection of seen-in-source and unseen summary tokens as targets. "Summarization Results": the seen/unseen proportion has "the most impact" on copying. | **Closest token-selection precedent.** Selection is hard 0/1 by membership in the source, in a masked summarizer rather than causal pretraining. |
| Li et al. 2022, [arXiv:2210.14431](https://arxiv.org/abs/2210.14431) | Section 4, Eq. 8–10: the neural LM fits the log-space residual of an n-gram LM. | A product-of-experts precedent in language modelling. The n-gram model is kept at inference. |
| Zhong, Lei and Chen 2022, [arXiv:2205.12674](https://arxiv.org/abs/2205.12674) | Section 3: local memory "still beneficial if we consider it during training". Table 15 (WikiText-103, 7M parameters) varies the probability of disabling memory in training. | Joint local memory helps, but memory is used in both training and testing. |
| Helm et al. 2025, [arXiv:2503.09202](https://arxiv.org/abs/2503.09202) | Abstract and Fig. 1: tokens where long context helps more than short context are weighted up. Fig. 2: more sparsity in the weighting helps short-context tasks but hurts long-context ones. | **Opposite sign** to C. A contrary design with a stated trade-off. |
| Utama et al. 2020, [ACL](https://aclanthology.org/2020.acl-main.770); Lin et al. 2024 Rho-1, [arXiv:2404.07965](https://arxiv.org/abs/2404.07965) | Abstract or search summary only. | Utama: debiasing without in-domain cost. Rho-1: token selection by excess loss over a reference model. Not verified in full text. |

## Closest contrary evidence

- [Godey and Artzi](../literature/L013.md) attribute most of their joint gain to gradient entering the backbone through the copy path. If that transfers, B's remaining advantage over C on seen tokens may come from the gate term above rather than from weighting.
- [Clark et al.](https://arxiv.org/abs/1909.03683) found example reweighting weaker than training jointly with the bias model, and found that removing a useful shortcut costs in-distribution accuracy. Both agree with C trailing B overall.
- [Helm et al.](https://arxiv.org/abs/2503.09202) weight context-predictable tokens *up* and report gains on long-context tasks. Downweighting them is not obviously the right direction for general compression.

## A discriminating test

Rerun the E020 joint recipe with the gate input changed to stop_gradient(z). The decoder then receives only the online w·∇log p, while the gate still trains. Score it with the E023 conditional scorer, where the gate cancels, and with copying disabled on seen tokens.

- **If it matches B's absent-token identity contribution and seen-token loss,** online decoder posterior weighting is enough to explain B. C's seen-token loss then comes from teacher timing.
- **If it falls toward A while B holds,** the joint gate gradient is the active ingredient, in line with Godey and Artzi's H.1.
- **If it matches B on absent targets but loses on seen ones like C,** the two terms explain different parts of B.

This is a proposal only, with no frozen forecast. It costs one training run of the E020 size.

## Search record and limits

All searches ran on 28 December 2026 through web search and arXiv, using generic terms without project text. Queries:
- product of experts bias-only model discarded at test time, example reweighting, learned-mixin
- language model training with copy mechanism removed at inference, posterior responsibility weighting
- Copy-Paste Language Models
- Learning from Failure relative difficulty weight
- confidence regularization debiasing trade-off
- controlling verbatim copying, seen and unseen tokens
- language model product-of-experts shortcut discarded at inference
- Rho-1 selective language modeling
- residual learning with n-gram LM
- TRIME local memory
- downweighting tokens copyable from context

Eight primary PDFs were fetched, and the passages cited above were checked directly. Not covered:
- citation-forward searches from Clark et al. and Godey and Artzi, the most likely route to a closer precedent
- OpenReview discussions
- non-English sources
- work published after this date

No examined paper splits evaluation by local absence and scores among absent candidates. This search cannot establish priority. L012 and L013 are already registered. Other links here are exploratory leads.

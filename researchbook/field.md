---
objective: Understand what determines generalization per unit of experience and how current methods trade data against compute.
next_search: Before locking the optimizer recipe, seek independent small-batch Muon and Nesterov comparisons in the first two targets per parameter, especially tied GQA with fused projections and measured Apple Silicon costs.
searches:
  - date: 2026-12-28
    where: "Public web, arXiv PDFs, ACL Anthology"
    query: "small language models low token budget AdamW Muon Nesterov paired data time tuning, learning rate, critical batch size, BabyLM optimizer"
    limits: "Selected primary sections. A100 timing and mixed objective development scores do not establish M4 cost or WikiText BPB."
    sources: [L038, L039, L040, L041, L042, L043, L044, L056]
  - date: 2026-12-28
    where: "Public web and arXiv PDFs"
    query: "Primer depthwise convolution QKV causal ablations negative, limited data recursive Transformers BabyLM factorized embeddings"
    limits: "Selected architecture comparisons. Search and hyperparameter selection, heavy reuse and downstream evaluation limit comparisons."
    sources: [L045, L046, L047]
  - date: 2026-12-28
    where: "Public web and arXiv PDFs"
    query: "copy paste language models stop gradient byte level, harmful gradient bottleneck causal test, tied embeddings, scaling vocabulary, pointer partitions, context cache, WikiText train validation overlap"
    limits: "Selected tables and counterexamples. Wiki-40B duplication rates do not estimate WikiText overlap. Prior L013 revisited including Appendices H.1 and H.2."
    sources: [L013, L048, L049, L050, L051, L052, L053, L054, L055]
  - date: 2026-12-28
    where: "Public web, arXiv, ACL Anthology and first-party NanoGPT reports"
    query: "NGRAMRES residual logit fusion, neural n-gram hybrid dropout, TRIME local cache, COUNT hints, Infini-gram, CoCoNTs, canonical BPE"
    limits: "Selected methods and tables. Heterogeneous reference corpus sizes. Technical reports and implementation observations distinguished from published comparisons."
    sources: [L013, L037, L101, L102, L103, L104, L105, L106, L107, L108, L109, L110]
  - date: 2026-12-28
    where: "Public web, arXiv PDFs and full-text index, ICML proceedings"
    query: "small model multi-token negative results, intermediate supervision, causal chunked context representations, contrastive and latent objectives, leakage and replication"
    limits: "Selected tables and methods. Check ordinary prediction costs, extra labels, repeated exposure and transfer to short contexts. No matched replication located."
    sources: [L016, L017, L018, L019, L020, L121, L122, L123, L124, L125, L126, L127, L128, L129, L130, L131, L132, L133]
  - date: 2026-12-28
    where: "Public web, arXiv PDFs, ACL Anthology and NeurIPS"
    query: "Shortformer staged training WikiText-103, document packing, paired restructuring, order and learning rate, replay spacing, hard tokens, data filtering and contrary validation losses"
    limits: "Selected English primary sections including preprints. Number of passes, sequence length, measurement and scoring budgets differ substantially."
    sources: [L011, L021, L024, L026, L027, L141, L142, L143, L144, L145, L146, L147, L148, L149, L150, L151, L152, L153, L154]
  - date: 2026-12-28
    where: Web search and arXiv
    query: WikiText-103 pointer sentinel copy-paste language modeling neural cache induction shortcut abstraction
    limits: Targeted search. Reading depth and transfer limits recorded per paper. No exhaustive coverage.
    sources: [L012, L013, L014, L015, L036, L037]
  - date: 2026-12-28
    where: Web search and arXiv
    query: small model negative results multi-token prediction future summaries next latent prediction phrase induction WikiText
    limits: Targeted search. Reading depth and transfer limits recorded per paper. No exhaustive coverage.
    sources: [L016, L017, L018, L019, L020]
  - date: 2026-12-28
    where: Web search and arXiv
    query: single epoch versus repeated data augmentation masking denoising spaced review language model pretraining
    limits: Targeted search. Reading depth and transfer limits recorded per paper. No exhaustive coverage.
    sources: [L021, L022, L023, L024]
  - date: 2026-12-28
    where: Web search and arXiv
    query: online selection learnability irreducible curriculum replay loss reweighting long context perplexity
    limits: Targeted search. Reading depth and transfer limits recorded per paper. No exhaustive coverage.
    sources: [L025, L026, L027, L028]
  - date: 2026-12-28
    where: Web search and arXiv
    query: BabyLM structural relational attention context dependencies latent prediction reasoning for compression
    limits: Targeted search. Reading depth and transfer limits recorded per paper. No exhaustive coverage.
    sources: [L029, L030, L031, L032]
  - date: 2026-12-28
    where: PubMed
    query: retrieval practice varied examples deductive inference transfer prioritized memory access gain need
    limits: Targeted search. Reading depth and transfer limits recorded per paper. No exhaustive coverage.
    sources: [L033, L034, L035]
  - date: 2026-12-28
    where: Web search and arXiv
    query: pretraining language models fresh repeated data cooldown late stage replay data repetition null results
    limits: L011 abstract and L005 section 3. No exact late-only matched WikiText design established.
    sources: [L011, L005]
  - date: 2026-12-28
    where: NeurIPS proceedings abstract and paper excerpts
    query: learning rate annealing area cooldown shape scaling law delay momentum low rate correction
    limits: Read relevant formulas and low-rate caveat after the linear and stepped scores. No fit to original training logs.
    sources: [L010]
  - date: 2026-12-28
    where: Web search, arXiv and CVPR proceedings excerpts
    query: mean age checkpoint averaging learning rate schedule EMA, Karras post hoc EMA standard deviation profiles
    limits: Found a useful profile descriptor in diffusion work. No direct comparison controlling mean age and integrated learning rate located in this search.
    sources: [L009]
  - date: 2026-12-28
    where: Web search and arXiv PDFs
    query: checkpoint averaging language models schedule cooldown small language models averaging hurts LAWA
    limits: Selected window comparisons and ablations. OpenReview access was limited. No exact WikiText setting verified.
    sources: [L004, L008]
  - date: 2026-12-28
    where: Web search and arXiv
    query: language models cooldown learning rate decay shape constant averaging 2026 last iterate schedule pretraining arxiv
    limits: Selected primary papers, abstracts and relevant figures. No exhaustive citation search.
    sources: [L003, L004]
  - date: 2026-12-28
    where: Web search and arXiv
    query: 2026 language model training repetition effective epochs data constrained scaling diminishing returns repeated data language modeling arxiv
    limits: Followed earlier references and recent preprints. Only L001 received a partial paper read in this group.
    sources: [L001, L002, L005, L006]
  - date: 2026-12-28
    where: Web search and direct arXiv lookup
    query: sample efficient language model training 2026 data selection fixed compute tokens pretraining arxiv
    limits: Narrow starting point on coverage versus quality. Selection overhead remains unverified.
    sources: [L007]
  - date: 2026-12-28
    where: Web search
    query: '"WikiText-103" "bits per byte" sample efficiency 26M training data limited'
    limits: No verified match to our exact tokenizer, scored bytes, validation rows and training compute in the results examined.
    sources: []
---
# How much generalization can we buy with one more byte?

## What could overturn our current view?

[The broader survey](chapters/survey.md) adds 56 records, bringing coverage to 93. Six lines of inquiry led to three proposed experiments. No external result matches all of our constraints. [The strategy reflection](reflections/R014.md) prioritizes a stronger ordinary learner as the critical comparison.

- [Optimization, architecture and disconfirmation](chapters/survey-architecture.md) examine small-model updates, causal local composition and whether copying repairs a gradient bottleneck. A backward-only rank intervention weakens a strong version of the bottleneck claim.
- [Residual prediction](chapters/survey-residual.md) separates information from earlier training batches, fixed readouts and learned use of hints. The largest gains often require far more indexed text.
- [Supervision and representation learning](chapters/survey-supervision.md) contrast independent future labels with a shared summary trained by ordinary predictions. Added labels and inference work are separate costs.
- [Data organization](chapters/survey-organization.md) compares short initial contexts, document packing, ordering, replay, selection and difficult tokens. Keeping every target while varying access to context is the most informative low-cost fallback.

## Which comparison should we trust?

[Sample efficiency](concepts/C001.md) depends on the denominator. The milestone counts every scored presentation, including repeats. Hold the tokenizer and evaluation rows fixed, and account for training, selection, optimizer work and the returned model. The [joint model](findings/F024.md) scored 1.278022 and 1.285140 BPB at 105,960,372 bytes. The paired ordinary models with fixed copying scored 1.295778 and 1.311414. The [fresh arm](findings/F021.md) reached 1.311625 under a different row policy. The target remains 1.25. We found no verified leaderboard for this exact task.

## Earlier field reviews

The first [frozen suffix test](findings/F022.md) and [training proposal](reflections/R004.md) led to the controlled copying studies. The following sections preserve how priorities evolved. The [new survey](chapters/survey.md) supersedes their proposed next searches.

## Five ideas for learning from less experience

The [research review](chapters/opportunities.md) evaluates the [starting intuitions](chapters/intuition.md). It covers 26 additions, 16 examined in selected full-text passages and 10 at abstract level. These include recent preprints. This is a targeted investigation, without independent reproduction or verification of priority claims.

- **Inductive bias and abstraction.** [Pointers](literature/L012.md), [transformer copy heads](literature/L013.md), [local caches](literature/L036.md) and [external retrieval](literature/L037.md) suggest a direct compression test. [Abstractive in-context learning](literature/L014.md) and [algorithm selection](literature/L015.md) argue for separate transfer probes.
- **Richer objectives.** [Multi-token prediction](literature/L016.md) varies with scale. [Future summaries](literature/L017.md) look stronger at high repetition. [LightMTP](literature/L018.md), [NextLat](literature/L019.md) and [phrase induction](literature/L020.md) suggest lower-cost variants. Gains on general tasks need a separate BPB check.
- **Consolidation.** [Augmentation](literature/L021.md), [masked inputs](literature/L022.md) and [denoising](literature/L023.md) attack overfitting. [Spaced review](literature/L024.md) targets retention. These objectives differ from paying for every presentation on new articles.
- **Adaptive experience.** [Learnability](literature/L025.md), [reference scoring](literature/L026.md), [context weighting](literature/L027.md) and [scheduled review](literature/L028.md) differ in the extra information and work required. Include simple uniform controls.
- **Transfer.** Compare [cue intervention](literature/L029.md), [relational attention](literature/L030.md), [structural transfer](literature/L031.md) and [reasoning for compression](literature/L032.md). [Varied practice](literature/L033.md), [deductive transfer failures](literature/L034.md) and [prioritized memory](literature/L035.md) inform designs, without establishing language-model effects.

## What changes the value of replay?

| Setting | Evidence | What to keep fixed |
| --- | --- | --- |
| Repeat a small corpus uniformly | [Muennighoff et al.](literature/L001.md) found little early penalty. Our [second-pass comparison](findings/F005.md) retained most of the fresh gain. | Number of presentations, model and evaluation |
| Concentrate repeats on a subset | [Hernandez et al.](literature/L002.md) report damage to copying. [Chudnovsky et al.](literature/L005.md) find the worst loss can occur at an intermediate concentration. | Total repeated positions and total training budget |
| Repeat a scarce domain among other text | [Sedova et al.](literature/L006.md) report more tolerance for repeats when optimizing target-domain performance. | Mixture share and separate target and background scores |

The disputed question is [which alternative defines harm](concepts/C002.md). In our [four-pass trial](findings/F007.md), validation improved on each pass while the gap to fresh text grew. Both statements can hold. A useful next test would vary how many rows supply a fixed number of replay positions. A [coverage-based sampler](literature/L007.md) gives a competing strategy if its scoring cost fits the budget.

[Chai and Xiong](literature/L011.md) distinguish value relative to stopping from cost relative to fresh data. Their abstract suggests a second pass can remain valuable. The [concentration study](literature/L005.md) interleaves repeated documents. Our [late substitution](questions/Q007.md) instead replaces all final batches while holding the rate schedule fixed. The [measured gap](findings/F021.md) favors fresh rows even though a second presentation delivered most of the gain.

## Which weights should we evaluate?

[Hägele et al.](literature/L003.md) show that late averaging can recover part of a cooldown gain. Our [averaging result](findings/F009.md) follows that ordering. [Ousherovitch and Wang](literature/L004.md) also tested the missing middle between the last checkpoint and the recent average. In one NanoChat comparison, that middle improved performance even though full averaging hurt.

This makes [how we choose the returned weights](concepts/C003.md) a separate experimental variable. The [original proposal](findings/F013.md) led to a [two-seed test](findings/F016.md). The halfway blend gave no practically important gain over raw cooldown. Retaining the running means enabled the [age and rate comparisons](findings/F017.md) and [distance test](findings/F018.md) without retraining.

## Snapshot timing

[Ajroldi et al.](literature/L008.md) motivate treating spacing and horizon as part of the estimator. The [NanoChat appendix](https://arxiv.org/pdf/2609.25482#page=16) also compares windows. Our long and short averages use six checkpoints each but differ in spacing and total span. Comparing them can locate a useful regime. It cannot separate those two causes.

[Karras et al.](literature/L009.md) describe averaging profiles by their width. For [equal mean ages](questions/Q006.md), also compute the spread in updates and the cumulative learning rate since each checkpoint. A linear cooldown gives older checkpoints disproportionately more exposure to larger rates. That makes matching age different from matching cumulative rate. Neither quantity measures the actual parameter displacement under Adam.

## Can we predict which cooldown wins?

[Tissue, Wang and Wang](literature/L010.md) propose a scaling law with a memory of earlier rate decreases. They also describe a variant that discounts extra progress when the rate is low. The two versions [give opposite rankings](findings/F015.md) on the [matched paths](findings/F014.md). The measured ranking agrees with the low-rate variant in this one comparison. A [prospective comparison](findings/F019.md) also favors the low-rate variant on a new path. Both comparisons share the same prefix. A [fresh paired initialization](findings/F020.md) replicated the two-drop ordering. Transfer to other data orders and the size of the predicted gain remain open.

The [unweighted](theories/T001.md) and [rate-weighted](theories/T002.md) explanations are recorded separately. Keep independent tests of low-rate weighting on the reading list. The [latest strategy](reflections/R003.md) retains the linear baseline for comparisons.

## Earlier implications for the goal

Keep the approved question. Before crediting any new data policy, compare it against the same schedule and weight-selection rule. Preserve a separate score for the raw final model. Report improvements in loss at a fixed budget separately from any estimate of bytes saved.

The [joint gate](findings/F023.md) extends the local comparison with a learned mixture and fixed suffix retrieval. Compare against more extensive frozen calibration before attributing the gain to changes in the decoder.

[Seed 43](findings/F024.md) confirms the paired signs on the same corpus. No new literature search this replication. Prioritize studies matching frozen and joint pointer training budgets.

[Full frozen calibration](findings/F025.md) narrows the joint advantage. No new literature search during this controlled comparison. Next seek conditional novelty scoring in cache and pointer studies.

[Local novelty decomposition](findings/F026.md) isolates an identity gain. No new external search during this diagnostic. Next investigate copy-mixture gradients and token weighting.

[Targeted gradient weighting](findings/F027.md) extends the local comparison with a batch permutation. No new external search during this pair. Next compare teacher weighting to joint mixture gradient controls.

The [gradient literature review](chapters/copy-gradient-literature.md) records searches, scope and contrary evidence on the learned pointer pathway. [Seed 43](findings/F028.md) supports sufficiency for the conditional metric. Next check prior controls for seen-only weighting.

The [repeat-only intervention](findings/F029.md) narrows the generic emphasis explanation on seed 42. No new external search during this run. Next seek within-class permutation controls for token difficulty weighting.

[Within-copyable permutation](findings/F030.md) suggests a role for support selection. No new external search this experiment. Next seek binary versus graded token weighting comparisons.

[Consolidation](findings/F031.md) closed the weighting work. The subsequent [broader investigation](chapters/survey.md) follows the [original survey plan](chapters/strategy-reset.md).

29 December 2026. The PyTorch migration was an internal replication with no external search. The optimizer search above remains open. See [R015](reflections/R015.md).

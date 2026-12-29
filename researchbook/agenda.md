# Agenda

## E037 complete · 29 December 2026

[Matched counts and same-target controls](evidence/EV042.md) support immediate local transfer. Next consider identical unrelated updates after each source and measure decay of the interaction and absolute gains in both panels. Preregister before scoring. No follow-up running.

## Qualitative review complete · 29 December 2026

The [E032–E036 review](chapters/transfer-examples.md) puts frequency controls first. Check feasibility of matching both component counts while varying adjacency. Compare pair endings with other occurrences of the same target and include endings beyond common articles. Preregister before scoring. Persistence comes later. No new study has started.

## E036 complete · 29 December 2026

No active jobs. The [whole-passage forecast](findings/F039.md) missed despite a [local completion effect](findings/F040.md). Before a curriculum trial, consider a test matching both token frequencies while changing adjacency, and measure how long the local gain survives unrelated updates. A rapid loss of the effect would weaken the case for a persistent representation. No follow-up has started.

## E035 complete · 29 December 2026

No active jobs. [Zero shared bigrams](findings/F038.md) gave an inconclusive primary result. Before investing in a curriculum, test whether exact pair reuse predicts a gain at matched letter-pattern similarity within the same passage population. Measure absolute loss changes as well as relative effects. E036 tested this paired comparison.

## E034 complete · 29 December 2026

No active jobs. [Natural transfer](findings/F037.md) survived removing uncommon vocabulary overlap. [Only three groups](evidence/EV039.md) balanced exact shared bigrams per source. Next proposal is to select for this balance before scoring and distinguish lexical phrases from punctuation and formatting. Check sample size and pattern separation first. E035 then excluded all shared adjacent pairs.

## E033 complete · 29 December 2026

No jobs running. [The fixed-vocabulary crossover](findings/F036.md) was inconclusive. Before testing a curriculum, consider a comparison with intact passages and stronger vocabulary controls. Check whether enough natural pairs exist at comparable pattern separation, and rule out article reuse. A different prefix would test checkpoint dependence. E034 subsequently used the same prefix with intact probes.

## E032 complete · 29 December 2026

No jobs running. [Immediate transfer](findings/F035.md) cleared the preregistered contrast, but the strictest exploratory overlap control was inconclusive. Next proposed test for [comparison](directions/D004.md) is to hold target token counts fixed and change ordering while controlling passage difficulty. Score transfer separately on shared and unshared targets. A null result would weaken the pattern explanation. Check article boundaries and replication on another prefix before planning a curriculum. E033 subsequently tested the order control.

## S015 closed on 29 December 2026

No active jobs. [Migration report](chapters/pytorch-migration.md) covers [native pairs](findings/F032.md), [continuations](findings/F033.md) and [controls](findings/F034.md). U did not fit. The public Researchbook now includes the completed S015 records. The historical launch code is in experiments/torch_port_s015. Outputs are in results/torch-native-pairs, results/torch-continuations and results/torch-controls. See [ledger](sessions/S015.json).

The earlier plan was to compare the proposed learning-through-comparison hypothesis against alternatives in residual learning, supervision, representation learning and data organization. Specify a disconfirming outcome and a matched baseline. Keep the optimizer comparisons in [R015](reflections/R015.md) as supporting controls. E032 tested the immediate transfer question first.

## After the literature investigation on 28 December 2026

**Survey complete. No jobs running.** The [synthesis](chapters/survey.md) and [R014](reflections/R014.md) close the exploration phase. [G001](goal.md) stays open. No new scores or test access. The next phase is the agreed 50% for substantially different mechanisms. Prior allocation percentages describe priorities, not elapsed time or new compute authorization.

1. Before training, settle the next time and storage budget. About 2,045 MiB of working files including the environment, excluding Git metadata, out of 2,048 MiB. A single BF16 endpoint needs about 51 MiB. Preserve existing checkpoints. Plan peak space for build and metrics or use streaming evaluation. No active timed session.
2. [First experiment](questions/Q010.md) challenges joint training with a better optimizer. Check for independent low-token Muon and Nesterov results and measured MLX performance. Freeze routing, rates, paired controls, compute and the common byte grid. Verify an M4 update against a tiny reference and time complete updates before launching. If feasible, compare optimized B and A against their original pairs on 42, then replicate qualifying effects on 43. Include fixed copying on A.
3. [Local QKV composition](questions/Q011.md) follows or moves first if matrix updates cannot fit. [A shared four-token summary](questions/Q012.md) is third. Screen for >0.003 BPB saved overall, challenge each mechanism with the controls in the [survey](chapters/survey.md), and track the absolute 1.25 goal. Do not select by an improved subgroup. Compare on matched work before attributing gains to the mechanism. Keep test sealed.


## Handoff for S014

**Paused before the broader literature phase at Kasper’s request.** [Consolidation](findings/F031.md) finished. No jobs remain. About 2045 MiB working files including the environment, excluding Git metadata. Budget storage before further runs. [Strategy and proposed questions](chapters/strategy-reset.md) and [handoff](reflections/R013.md). No broader search started. G001 remains open.

## Handoff for S013

[Seed 43 shuffles](findings/F030.md) finished. No training jobs remain. About 2041 MiB used. Retained losses only. G001 remains open. Follow [R011](reflections/R011.md) by replicating K before simplifying. Plan storage before new runs. Consider [assignment alternatives](chapters/weight-assignment.md).

## Handoff for S012

[Repeat-only shuffle](findings/F029.md) complete. No active jobs. About 2034 MiB used. Validation losses retained, checkpoints discarded. G001 remains open. Follow [R010](reflections/R010.md) with a new budget. Check related evidence on within-class permutations and difficulty weighting.

## Handoff for S011

[Replication](findings/F028.md) complete. No jobs remain. 2029 MiB used. No C or D checkpoints retained. Seed 43 per-token losses support additional readout scoring. Follow [R009](reflections/R009.md) with the [repeat-only shuffle](chapters/repeat-control.md) under a fresh budget. G001 remains open.

## Handoff for S010

[Targeted weighting and shuffle](findings/F027.md) completed. No jobs remain. About 2025 MiB used. No C or D checkpoints retained. Follow [R008](reflections/R008.md) with a new budget. Seek evidence on example reweighting and copy gradients. G001 remains open.

## Handoff for S009

[Conditional scoring](findings/F026.md) is complete. No jobs remain. G001 remains open. Follow [R007](reflections/R007.md) and look for prior work on copy-mixture gradient weighting. No new training authorized by this diagnostic.

## Handoff for S008

[Full frozen calibration](findings/F025.md) completed on both seeds. No jobs remain. About 2024 MiB used. G001 remains open. Next follow [R006](reflections/R006.md) using existing models. Search for work on lexical novelty calibration and conditional evaluation of copying.

## Handoff for S007

[Seed 43 replicated the gain](findings/F024.md). All jobs ended. The endpoint is saved. Storage is about 2024 MiB of 2048 MiB. Keep G001 open. Follow [R005](reflections/R005.md) with a stronger frozen gate comparison and look for matched frozen versus joint pointer studies. Plan storage before new runs.

## Handoff for S006

The [learned gate](findings/F023.md) cleared the screen. Both checkpoints are saved and all jobs finished. Project storage is about 1973 MiB. G001 remains open.

1. Replicate on seed 43 against E011 fixed copying with the same byte checkpoints where available. Plan storage before training.
2. Fit a stronger frozen gate on training data with explicit compute accounting. Check whether joint training consistently improves absent targets. Keep the validation split unchanged and the test split sealed.


## Handoff for S005

The [frozen copying screen](findings/F022.md) is complete. Both saved models passed with suffix lookup. No training or test-set evaluation occurred. All jobs finished. Project storage is about 1870 MiB. A training run requires a new budget.

1. Follow [R004](reflections/R004.md). Before training, verify causal alignment, measure gate overhead and fix the byte checkpoints. Use prefix-only features such as match length, count, distance and successor agreement. Never include the target in the gating decision.
2. Compare raw, fixed suffix mixture on raw, a gate fitted with a frozen backbone and joint training. Count all scored presentations and compute. Separate present and absent targets. A win over raw alone would leave [training efficiency](questions/Q008.md) unresolved.
3. Retain [cue variation](questions/Q009.md) and concentration as alternatives if the learned mechanism adds little. G001 remains open.

## Handoff for S004

The [late replay trial](findings/F021.md) is complete. Both branches stopped at update 3251 and no jobs remain. G001 remains open. Project storage is about 1865 MiB. No new checkpoints were retained. Further training requires new authorization.

1. Follow the [strategy review](reflections/R002.md) and check the [field map](field.md) for experiments separating spacing from [concentration](concepts/C002.md). The [interleaved document study](literature/L005.md) differs in timing and sampling unit.
2. Compare 10,400 different prefix rows once against 5,200 rows twice during the same cooldown. The E018 tail byte total is odd, so exact doubling requires a new even target for both arms. Verify feasibility before freezing a forecast and account for spacing between repeats. Keep a randomized uniform replay control.
3. Test another independent prefix and row draw before adopting a general policy. A matched early comparison at this size would be required to attribute differences to timing alone.

## Handoff for S003

The requested [independent replication](findings/F020.md) is complete. Seed 44 confirmed the linear advantage. Keep G001 and return to the data question with paired baselines. All jobs finished. Project storage remains about 1864 MiB. No new checkpoints were retained. Further training requires new authorization.

## Handoff for S002

Kasper authorized the two-drop experiment only. Training and validation are complete. No jobs remain. G001 is unchanged. The [two-drop result](findings/F019.md) favors linear on both metrics. No test data were used. Further training requires new authorization.

## Handoff for S001

Kasper authorized one additional hour on 28 December 2026 from 00:11:22 to 01:11:22 UTC. All jobs finished. No paid services, new data or test-set evaluations. The M4 ran one trainer at a time. The 5201 new updates cover three tails on the existing prefix and one fresh initialization. The project occupies about 1864 MiB of the 2048 MiB limit. Recheck storage before reserving another run.

Keep G001 and the 1.25 milestone. No result here warrants a goal revision. At 105,960,372 bytes the first raw linear model scored 1.312699 and the second 1.330483 BPB. Only seed 42 tested alternative schedules. [Reproduction notes](../experiments/schedule/streaming.md) cover the retained .runs/E011 vectors, which are evaluation weights without optimizer state. New training requires a fresh budget.

## Previous handoff

G001 remains the approved scientific goal. Kasper authorized the remaining 50 minutes in chat from 22:14:07 through 23:04:07 UTC on 27 December 2026. All training and scoring finished within the window. No job is running. Additional execution requires a new time budget. No paid services, new datasets or test-set evaluations were used.

The local M4 ran one trainer at a time. The shared prefix and three endpoints are in .runs/E005. Never resume the new endpoints as historical checkpoints. Their internal IDs do not encode the changed rate function. See [reproduction notes](../experiments/schedule/README.md) and [raw results](../results/E005-summary.json).

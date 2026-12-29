# What replicated in PyTorch?

28 December 2026 · [Implementation](../../experiments/torch_port_s015/README.md) · [Prospective checks](../../experiments/torch_port_s015/protocol.md) · [Comparison](../../results/torch-comparison.json)

**The six-seed small-model training result replicated. The 26.75M model's saved-weight scores reproduced on both seeds. Native full-size training reproduced the joint advantage on both seeds. Three of six absolute scores matched within 0.003 BPB.** These are migration checks. No new milestone score, training method or change to the goal is claimed. No test data were accessed.

## Independent training with native PyTorch initialization

[Original E002](../experiments/E002.md) and [PyTorch rerun](../../results/torch-replay.jsonl) used seeds 101 through 106 with identical paired training rows and byte counts. For each seed the 1,509,888-parameter model trained for 256 updates, then three copies of model and optimizer continued for 256 updates each. The two fresh replicas give a numerical variation check. The original pilot used AdamW without bias correction. The port implements that update separately from the main trainer. Initial weights follow the original distributions with PyTorch's random generator.

| Mean across six seeds | MLX | PyTorch |
|---|---:|---:|
| Validation BPB decrease with fresh rows | 0.084338 | 0.083910 |
| Validation BPB decrease with replay | 0.081415 | 0.079684 |
| Mean fraction retained by replay | 96.44% | 95.11% |
| Fresh advantage on validation | 0.002923 | 0.004226 |
| Absolute gap between fresh replicas | 0.000317 | 0.000590 |
| Replay advantage on familiar rows | 0.037107 | 0.033669 |

Fresh beat replay on validation, and replay beat fresh on familiar rows, in all six PyTorch pairs. Both continuations beat their branch point. The direction agrees with [F005](../findings/F005.md). Effect sizes differed. The rare-token contrast favored a larger fresh benefit in six pairs here and five originally. The six runs share one validation set. Agreement here does not establish a general replay rate or predict the full-size copying result.

## Scoring the original full-size models

The [PyTorch evaluator](../../experiments/torch_port_s015/verify.py) independently implemented the suffix rule, matched all 268,800 lengths, eligibility flags and target votes against E019 within float precision and verified the content byte counts. [All 37 comparisons](../../results/torch-parity-expanded.json) across ten retained weight sets were within 0.000014 BPB. The declared tolerance was 0.001. Several comparisons share the same logits.

| Validation BPB on 1,085,549 content bytes | Original | PyTorch |
|---|---:|---:|
| A42 ordinary | 1.312706 | 1.312706 |
| A42 fixed 5% copy rule | 1.295778 | 1.295776 |
| B42 learned gate | 1.278022 | 1.278017 |
| A43 ordinary | 1.330483 | 1.330492 |
| A43 fixed 5% copy rule | 1.311414 | 1.311423 |
| B43 learned gate | 1.285140 | 1.285153 |

The [joint advantage](../findings/F024.md) over the fixed rule was 0.017759 and 0.026269 BPB on the imported PyTorch models. The identity term accounted for 95.7% and 92.7% of the absent-target savings against the nonlinear frozen gate, consistent with [F026](../findings/F026.md). Conditional top-one accuracy varied by up to 0.0251 percentage points. The constant, mean-rate and cooldown scores retained their ordering. The two retained seed-43 snapshot averages also reproduced. These checks test the evaluator and saved tensors only.

## Training checks on the full decoder

- Refit the 32-update linear calibration from zero on 1,043,595 replayed bytes for each seed. The [seed 42](../../results/torch-calibration-42.json) and [seed 43](../../results/torch-calibration-43.json) endpoint differences from the original calibration were −0.0000031 and +0.0000088 BPB. The accompanying 32-update nonlinear scores are diagnostic. Full E022 fit scores above used saved gate parameters.
- Ran the first eight A and B updates on each seed with MLX used only to initialize matching matrices. The maximum absolute loss discrepancy was 0.000170 nats per target. Native [A](../../results/torch-native-A.json) and [B](../../results/torch-native-B.json) also completed three updates each without MLX. Native random streams differ from the historical ones.
- Checked the first three updates of each C, D, R, K and U training rule on seed 42. Each maximum loss difference was below 0.00008. These are implementation checks. They do not replicate the full weighting and shuffle endpoints.
- Restored the step-2601 A42 weights and both Adam moments. Ran four updates each on original, replay and fresh tails. The first resumed original gradient norm was 1.061013 against 1.061163. The next differed more at 2.4622 versus 2.3113. Identical trajectories cannot be assumed. These were preliminary checks before S015.

## Native training from scratch, 29 December 2026

[Paired evidence](../evidence/EV034.md) · [Finding](../findings/F032.md)

| Seed | Ordinary | Fixed | Joint | Fixed minus joint | PyTorch minus MLX in the same order |
|---|---:|---:|---:|---:|---|
| 42 | 1.312524 | 1.296718 | 1.283968 | 0.012750 | −0.000182, +0.000940, +0.005946 |
| 43 | 1.320478 | 1.304245 | 1.287712 | 0.016533 | −0.010005, −0.007170, +0.002572 |

Both gains exceeded 0.003 BPB. Native initialization differs from MLX. The written protocol preceded scoring, but E029 has no forecast receipt. Each model saw 105,960,372 bytes. Median throughput was 7,026–7,091 targets/s on MPS. No CUDA check. The best native model missed 1.25 by 0.033968 BPB.

## Imported-state continuations

[Seven tails](../evidence/EV035.md) reproduced every predicted contrast from step 2,601. Linear beat two drops by 0.002969 BPB and the other schedules by more. Long averaging helped constant and hurt linear. Fresh beat replay by 0.004638 and replay retained 94.34% using the historical fork score. All seven raw endpoint differences were below 0.000028 BPB against the specified references. These runs share the MLX prefix.

## Frozen and weighted controls

[Gate and weighting evidence](../evidence/EV036.md) records the extra passes. Joint beat the better frozen gate by 0.004698 and 0.007344 BPB. Each row below is a seed-42 model. Identity is the conditional identity contribution on absent targets. Seen is the raw contribution on visible targets.

| Arm | Raw | Fixed | Identity | Seen |
|---|---:|---:|---:|---:|
| A | 1.312524 | 1.296718 | 0.817768 | 0.433951 |
| C | 1.355867 | 1.313620 | 0.808387 | 0.490912 |
| D | 1.317523 | 1.301972 | 0.821620 | 0.434960 |
| K | 1.351987 | 1.314043 | 0.810772 | 0.486069 |
| R | 1.324147 | 1.304584 | 0.818389 | 0.449126 |

C improved absent identity but lost overall. K retained 74.57% of the gain and R retained −6.62%. U did not fit. One C run gives no estimate of replicate drift.

## S015 execution log

At 23:19 UTC the original serial launcher was live and A42 had reached step 1,000. Its launch snapshot stays fixed through E029. The public checkout now tests row selection with synthetic indices and reports the paired effect without requiring historical scores. Missing reference comparisons remain null. All seven port tests, five baseline tests, Ruff and the baseline measurement passed. The public loader verified the supplied train and validation digests and counted 105,960,372 and 1,085,549 scored bytes respectively. No data or archived outputs were moved.

All training stopped by 10:02 UTC. A one-step public MPS check reproduced the initial A42 loss and norm. The archived E029 launch code is in experiments/torch_port_s015. The analysis package in reproductions/E029 checks the paired gain from the recorded endpoints.

# What replicated in PyTorch?

28 December 2026 · [Implementation](../../experiments/torch_port_s015/README.md) · [Prospective checks](../../experiments/torch_port_s015/protocol.md) · [Comparison](../../results/torch-comparison.json)

**The six-seed small-model training result replicated. The 26.75M model's saved-weight scores reproduced on both seeds. Full-size training from scratch remains unverified.** These are migration checks. No new milestone score, training method or change to the goal is claimed. No test data were accessed.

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
- Restored the step-2601 A42 weights and both Adam moments. Ran four updates each on original, replay and fresh tails. The first resumed original gradient norm was 1.061013 against 1.061163. The next differed more at 2.4622 versus 2.3113. Identical trajectories cannot be assumed. No continuation was run to completion.

## Remaining work

PyTorch 2.15.0 on MPS with BF16 decoder computations and FP32 master parameters achieved about 7,100 targets/s in the short matched A/B checks after the first update, against about 13,600 in historical MLX runs. This is a preliminary local measurement, with no CUDA test. Four full runs project to about 4.2 hours before evaluation and slowdowns. The [serial launcher](../../experiments/torch_port_s015/pair.py) compares both architectures within each seed against the stored endpoints. It is ready for an approved time and space allowance. Use independent native initialization for the portability test and retain the original MLX results as a separate reference. No active jobs remain from this check.

## S015 execution log

At 23:19 UTC the original serial launcher was live and A42 had reached step 1,000. Its launch snapshot stays fixed through E029. The public checkout now tests row selection with synthetic indices and reports the paired effect without requiring historical scores. Missing reference comparisons remain null. All seven port tests, five baseline tests, Ruff and the baseline measurement passed. The public loader verified the supplied train and validation digests and counted 105,960,372 and 1,085,549 scored bytes respectively. No data or archived outputs were moved.

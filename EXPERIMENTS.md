# Experiment workflow

Run commands from the repository root. The [Researchbook](researchbook/agenda.md) records the scientific decisions. Use a Researchbooks checkout with the `direction`, `journal` and `reproduce` commands. If it is installed in a sibling checkout, use `../researchbooks/.venv/bin/researchbooks` in place of `researchbooks`.

## Prepare the training environment

```sh
uv sync --locked
uv run --locked python -m unittest -v
uv run --locked python -m unittest discover -s tests -v
uv run --locked python experiments/torch_port/test_port.py
```

The lock targets Python 3.12 and the native PyTorch stack. The historical MLX experiments and optional MLX initialization need their original dependencies. Keep Python assertions enabled for the training checks.

## Where an experiment lives

| Responsibility | Example |
| --- | --- |
| Question, method and decision rule | [E029](researchbook/experiments/E029.md) |
| Training command and configuration | [Runner](experiments/E029/run.py) and [protocol](experiments/E029/config.toml) |
| Shared model, data, training, scoring and checkpoints | [Python package](src/sample_efficiency/) |
| Evidence and interpretation | [EV034](researchbook/evidence/EV034.md) and [F032](researchbook/findings/F032.md) |
| Numerical check and pinned inputs | [Reproduction package](reproductions/E029/) |
| Verification history | [Researchbooks attempts](researchbook/reproductions/E029/) |

The [S015 snapshot](experiments/torch_port_s015/) preserves the historical launch implementation. The E029 runner uses the extracted code for future paired runs. The [migration guide](experiments/torch_port/README.md) covers the original commands, E030 continuations and E031 controls.

## Check the E029 analysis

On a fresh checkout, use the standard-library check. It verifies the manifest and file hashes, then runs the calculation in a temporary directory containing only the declared inputs.

```sh
python3 -m unittest discover -s tests -p test_reproduction.py
```

Researchbooks blocks `--run` when the full book has missing evidence. On a machine with the historical results restored under `results/`, check their hashes with `shasum -a 256 -c researchbook/results.sha256`, then run the audited check.

```sh
researchbooks reproduce E029
researchbooks reproduce E029 --run
researchbooks reproduce E029 --history
```

The four [published endpoints](reproductions/E029/endpoints.json) are the A fixed and B joint validation BPB values from the four traces in EV034. The check subtracts joint from fixed on each seed and compares the smaller gain with the recorded value to within 1e-12 BPB. This tolerance covers arithmetic on saved values only. Both gains must exceed 0.003 BPB. The check establishes the paired contrast. It cannot establish training reproducibility or numerical equivalence with MLX.

## Add a study

1. Read `researchbooks status --json`, the agenda and relevant findings. Check for pauses, unresolved reviews, existing commitments and authorization. Use `researchbooks new --help` to create the experiment and use its assigned ID everywhere.
2. Use `researchbooks direction list` and link the ID to each relevant line of inquiry. For example, E029 belongs to [copying](researchbook/directions/D001.md) and [PyTorch replication](researchbook/directions/D003.md). Record the competing explanation and the outcome that would change the next decision.
3. Put the runner, TOML configuration and new mechanism in `experiments/<ID>/`. Import reusable components from `sample_efficiency`. For a compatible decoder, pass a factory taking the joint-gate flag to `train.run(args, model_factory=...)`. For a different learning objective, keep its update logic in the experiment. Promote code when another study reuses it.
4. Test on synthetic inputs. Record the protocol and predictions with `researchbooks predict` before seeing results. Commit the launch code, configuration and lock before a consequential run. Keep evidence for negative outcomes too.
5. Use a fresh `results/<ID>/<run>/` directory. Record the command, Git revision, working tree state, software, device, seeds and input hashes. The E029 runner writes `run.json` before launching children. Each decoder report includes the resolved options, PyTorch version, scored bytes and provenance. A dirty or unknown revision requires reconciliation before reporting a reproducible result.
6. Link the evidence, code and findings. Assess the forecast, update the agenda and record decisions in the journal. Keep the test split sealed. A new independent replication gets its own ID.
7. For a numerical claim, use `researchbooks reproduce <ID> --init`. Declare every required regular file, the execution command, expected metric and justified tolerance. The verifier runs in a temporary directory and writes `result.json`. Inspect the files, pin with `--pin`, then use `--run` and inspect the history. Commit the manifest, verifier, publishable inputs and generated `inputs.json`. Investigate drift before repinning. Recover earlier revisions through Git.

## Launch a paired run

Only run training within the agreed resources. Prepare the original training and validation rows and tokenizer listed in [the baseline manifest](baseline-manifest.json). Supply their directory and the authorized time allowance in seconds. Use a device supported by the locked environment.

```sh
uv run --locked python experiments/E029/run.py \
  --data "$DATA" --device mps --seconds "$SECONDS_ALLOWED" \
  --directory "results/E029/$RUN_ID"
```

The default runs A and B on seeds 42 and 43. The optional historical comparisons read local E020 and E021 results. Keep corpus files, logs, weights, unabridged results and direction ZIPs outside Git. A direction snapshot may include linked private artifacts. Review its contents before sharing.

# PyTorch experiments

Run the commands below from the sample-efficiency repository root. This directory is separate from the historical MLX experiments. Python 3.12 and PyTorch 2.15.0 were used for the migration checks on an M4. The portable training path needs PyTorch and NumPy. Safetensors is needed for importing historical weights. Use an existing environment or install the packages in requirements.txt into a dedicated environment with sufficient space. CUDA installations need the PyTorch build for that GPU. Only MPS training and CPU unit tests have been checked locally.

Use an existing, verified copy of train.rows, validation.rows and tokenizer.json from the original preparation. Set --data PATH if they are outside .runs/E005. File digests are checked against baseline-manifest.json. No test split is read. The historical comparison requires the retained .runs and results files on this machine. A clean checkout alone does not include them. Run Python with assertions enabled.

## Start here

Use Python 3.11 or newer. The unit tests use synthetic inputs and need no data files.

```sh
python -m pip install -r experiments/torch_port/requirements.txt
python experiments/torch_port/test_port.py
mkdir -p results
DATA=/path/to/prepared/files
python experiments/torch_port/train.py --data "$DATA" --arm A --device mps --seed 42 --steps 8 --seconds 120 --skip-eval --output results/native-smoke.json
python experiments/torch_port/replay.py --data "$DATA" --device mps --seconds 950 --output results/replay-new.jsonl
```

## Full decoder training

The main decoder has 8 layers, width 512, grouped-query attention with 8 query and 2 KV heads, adjacent-pair RoPE, RMSNorm, SwiGLU, tied embeddings and 26,747,392 backbone parameters. B adds 517 parameters. Master weights and optimizer state are FP32. The decoder uses BF16 by default and the gate uses FP32. Use --dtype float32 with train.py for a CPU debugging run. Changing precision changes the experiment. Keep microbatches at 4 rows, four accumulations per update, 512 targets per row.

The following are example launches, subject to the research budget. Use a new directory. The pair runner enforces a single elapsed limit, runs serially, writes per-arm logs and JSON, and computes the paired contrasts. Its default is two seeds. Omit --save for evaluation in memory. An FP32 weights-only .pt file is about 102 MiB. No new run is necessary to read the archived checks.

```sh
python experiments/torch_port/pair.py --data "$DATA" --device mps --seeds 42 43 --seconds 21600 --directory results/new-pairs
```

The paired gain is fixed minus joint validation bits per byte. A gain above 0.003 passes the directional check. Without results/E020.json (42) or results/E021.json (43), the corresponding delta_from_mlx and close_endpoints fields are null.

Use --device cuda on a suitable GPU. Initialization is native PyTorch by default. To reproduce the original random stream for matched checks on the Mac, supply --mlx-init with MLX installed. That option uses MLX only for initial random matrices. Updates, loss, attention, gate and evaluation still run in PyTorch. The two native arms start with identical backbones. A shared integer seed does not align random streams across frameworks.

## Interventions

- A trains the ordinary model. B trains the joint suffix gate. Both report raw and fixed 5% copy scores. B also reports learned copying. Native checkpoints from --save are for inference or frozen teachers.
- The default schedule is linear cooldown. Alternatives are constant, mean, step and two-drop. For A42, --prefix imports the MLX step-2601 master weights and both Adam moments. The --steps value is always the absolute endpoint. The original starts, fresh and replay tails are selected by --tail original, fresh or replay. The alternative tails need results/E018-sample.json. --averages scores six-snapshot averages over two spacings and halfway blends.
- calibrate.py accepts --steps 32 or 3251. The first fits the short gate. The second additionally fits the full E022 gates. Supply --base A.pt and --save gates.npz to use a PyTorch decoder and save fitted parameters. The original retained A is the default.
- C uses the frozen teacher to weight the student loss. Supply --teacher A.pt --gates gates.npz as a pair, or omit both to use the original E022 teacher. Use --weights C.npy to write the unnormalized detached weights. They require about 102 MiB at full length. D, R and K consume that same stream with --weights C.npy, permuting all positions, visible repeats or positive copy votes respectively. Use only a completed C run with the identical seed, length and order. U uses 0.4 on positive votes, 1 elsewhere, without a teacher.
- Individual scripts check training time at batch boundaries. Allow additional time for evaluation and saving. The paired launcher also applies a process timeout. Training reports student presentations and unique row bytes. Frozen teacher training, replay and other development runs require separate accounting.

## Historical checks requiring the original archives

Use a fresh output name each time. The [comparison rules](protocol.md) were recorded before scoring.

```sh
python experiments/torch_port/verify.py --device mps --output results/parity-new.json
python experiments/torch_port/calibrate.py --device mps --seed 42 --steps 32 --seconds 150 --output results/fit42-new.json
python experiments/torch_port/compare.py
```

verify.py scores original saved tensors. It checks all suffix votes against E019 and compares each specified scalar with its reference. The gate gets five causal features, the normalized decoder state and eligibility. Only the loss sees the target's vote. Suffixes are limited to four tokens and reset at special tokens. The conditional evaluation uses the fixed validation layout, with no internal resets. It partitions the score on locally absent tokens into mass and identity contributions. Top-one is descriptive because rounding can change near ties.

replay.py trains the two-layer E002 model on the six historical samples using native PyTorch initialization. The first 256 updates are shared within a seed. Each continuation gets its own copy of model and optimizer state. Two fresh replicas measure variation. compare.py reads the archived torch-*.json files and original logs, independent of the model runtime. Output from a future rerun should be kept separate.

The archived continuation suite also needs the original prefix, sample indices and training logs. The controls suite expects saved native pair checkpoints. Neither suite is required for ordinary paired training.

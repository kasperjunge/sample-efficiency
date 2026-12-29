# Sample Efficiency

**How can language models learn more from less experience?**

Imagine a model that learns as much from one book as another model learns from two. What would it do differently? I want to predict which changes help a model generalize, when they help and why.

My first goal is to reach **1.25 validation bits per byte with half the training bytes** and no extra compute. Here's the single run that gave me that target.

![Validation loss falls from 2.17 to 1.21 bits per byte. The first observation at or below 1.25 comes after 212 MB of training, about twice the proposed budget.](baseline.svg)

## Check a result

The [E029 analysis](reproductions/E029/) checks whether learned copying beat a fixed rule on both seeds. It uses four published validation scores and requires no dataset, checkpoints or GPU. With Python 3.12, run the isolated check from the repository root.

```sh
python3 -m unittest discover -s tests -p test_reproduction.py
```

See the [experiment workflow](EXPERIMENTS.md) for the locked environment, Researchbooks verification, and how to add a study. See the [PyTorch training guide](experiments/torch_port/README.md) to run the decoder and paired copying experiments with prepared data.

## Research history

Start with the [current understanding](researchbook/understanding.md) and [experiment records](researchbook/experiments/). The [historical experiments](experiments/README.md) include the original replay trials and [schedule comparisons](experiments/schedule/README.md). The [S015 snapshot](experiments/torch_port_s015/) preserves the PyTorch code used for the E029 launch.

Datasets, checkpoints and run outputs stay local. A fresh clone can read the research history, but Researchbooks reports missing evidence until the corresponding files are restored under `results/`. From the repository root, run `shasum -a 256 -c researchbook/results.sha256` to verify the historical outputs once restored.

## Find the first observation

Run this in the repository with Python 3.9 or later. It reads [20 measurements](baseline.csv) using only the standard library.

```sh
python3 measure.py
```

```text
Previous observation: step 6000 | 195,625,109 bytes | 1.257452 BPB
First at or below 1.25: step 6500 | 211,932,947 bytes | 1.244494 BPB
Half budget: 105,966,473 scored training bytes
```

Try `python3 measure.py 1.30`. A slightly easier target moves the first qualifying observation back to step 4500.

Lower bits per byte (BPB) means better prediction on held-out text. I count each presentation of a training byte. Reading the same book twice costs twice as many bytes, even though the second pass adds no new text.

## What would count as progress?

The reference model had 26.75 million parameters and trained on WikiText-103. I chose 1.25 after examining this run. The observations are spaced apart, so I don't know exactly when it first reached that score.

The half-budget result is an **open research goal**. To test it, I need to fix the evaluation protocol and compute budget in advance, then compare multiple runs at the same checkpoints.

[Research questions and measurement details](METHOD.md) · [Data manifest](baseline-manifest.json) · [MIT license](LICENSE)

Questions and corrections are welcome in GitHub Issues. Please include the command and output when reporting a discrepancy.

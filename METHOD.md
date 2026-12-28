# Measuring sample efficiency

## Research questions

- What makes one experience more valuable for learning than another?
- How do language models acquire knowledge, retain it and apply it in unfamiliar situations?
- How do data, computation, architecture and learning algorithms interact to determine sample efficiency?
- Which limits on sample efficiency are fundamental, and which arise from the design of current systems?
- What principles of efficient learning hold across architectures, scales and domains?

## Reading the baseline

[baseline.csv](baseline.csv) contains 20 observations from one historical training run. The model was evaluated on 525 validation rows with 268,800 target positions. The test split does not enter this analysis.

| Column | Meaning |
| --- | --- |
| `step` | Completed training updates |
| `targets` | Cumulative prediction positions, 16 rows × 512 targets per update |
| `scored_content_bytes` | Cumulative byte widths of the training content tokens being predicted |
| `validation_bpb` | Recorded validation loss in bits per content byte |

The first token in each 513-token row supplies context. The next 512 are prediction targets. For byte-level BPE, each symbol in the encoded vocabulary represents one byte. Special tokens outside the content vocabulary contribute zero bytes.

[measure.py](measure.py) scans in step order, compares unrounded scores with the requested threshold and rounds the half budget down to whole bytes. The chart connects observations to guide the eye. No score was recorded at the proposed budget.

## Testing the goal

Use the same tokenizer, context policy and validation rows. Choose the last complete update within 105,966,473 scored training bytes before looking at validation scores. Count repeated presentations and record distinct data separately.

The reference used 53,248,000 prediction targets through step 6500. For a different model or training algorithm, account for forward and backward passes, optimizer work and data selection. Target count alone cannot establish equal compute. Compare multiple seeds with a concurrent control and report each result. A single success at the proposed budget would still leave uncertainty about the actual reduction in bytes needed.

## Provenance and reproducibility

The source corpus is [WikiText-103, raw version 1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher. See [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). The [manifest](baseline-manifest.json) identifies the source revision, file digests and prepared splits.

Anyone can check the threshold calculation with `python3 measure.py` and run the tests with `python3 -m unittest -v`. The repository includes aggregate measurements and metadata. The [MIT license](LICENSE) covers the original code, documentation, figure, measurements and metadata here. WikiText remains under its own terms. No corpus text, tokenized rows or model weights are distributed.

### Reconstructing the table from the original run

[baseline.py](baseline.py) is an archival utility for anyone who already has the original run directory. Downloading WikiText alone cannot recreate the training log. The five inputs below are external to this repository.

- `manifest.json` matches the published manifest.
- `tokenizer.json` contains the original byte-level vocabulary.
- `train.rows` and `validation.rows` contain packed little-endian 16-bit token IDs.
- `scores.jsonl` contains the original evaluation records, including step, split, target count and content bits per byte.

With Python 3.11+ and NumPy installed, set `RUN_DIR` to that directory and run the following from the repository root.

```sh
python3 baseline.py "$RUN_DIR" > rebuilt.csv
cmp baseline.csv rebuilt.csv
```

The script verifies the tokenizer and row digests, reconstructs the byte counts and copies validation scores through step 9000. The comparison matched all 20 rows when preparing this release. It checks the stored measurements without retraining the model or recomputing its predictions.

"""Reconstruct cumulative scored bytes from the original training run."""
import csv
import hashlib
import json
import sys
from pathlib import Path


def verify(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected file digest for {path}')


def main(root):
    import numpy as np

    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest != json.loads(Path(__file__).with_name('baseline-manifest.json').read_text()):
        raise ValueError('Run manifest differs from the published baseline')
    verify(root / 'tokenizer.json', manifest['tokenizer_sha256'])
    verify(root / 'train.rows', manifest['train']['sha256'])
    verify(root / 'validation.rows', manifest['validation']['sha256'])
    vocab = json.loads((root / 'tokenizer.json').read_text())['model']['vocab']
    if set(vocab.values()) != set(range(8189)):
        raise ValueError('Unexpected vocabulary indices')
    # Each Unicode symbol in this byte-level BPE vocabulary encodes one byte.
    widths = np.zeros(8192, dtype=np.int64)
    for symbol, index in vocab.items():
        widths[index] = len(symbol)
    rows = np.memmap(root / 'train.rows', dtype='<u2', mode='r').reshape(-1, 513)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['step', 'targets', 'scored_content_bytes', 'validation_bpb'])
    start = total = 0
    for line in (root / 'scores.jsonl').read_text().splitlines():
        score = json.loads(line)
        if score['split'] != 'validation' or score['step'] > 9000:
            continue
        end = 16 * score['step']
        if not start < end <= len(rows):
            raise ValueError('Expected increasing steps within the training data')
        if score['targets'] != manifest['validation']['targets']:
            raise ValueError('Unexpected validation target count')
        total += int(widths[rows[start:end, 1:]].sum())
        writer.writerow([score['step'], end * 512, total, score['content_bits_per_byte']])
        start = end


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path, help='Original run files (see METHOD.md)')
    main(parser.parse_args().run_directory)

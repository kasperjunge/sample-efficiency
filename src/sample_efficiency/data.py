"""Read the pinned corpus and compute token byte widths."""

import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(".runs/E005")
RESULTS = Path("results")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def dataset(split, root=DATA):
    if split not in ("train", "validation"):
        raise ValueError(split)
    meta = read(Path("baseline-manifest.json"))
    file = root / (split + ".rows")
    if sha(file) != meta[split]["sha256"]:
        raise ValueError(f"Dataset mismatch: {split}")
    if sha(root / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer mismatch")
    vocab = read(root / "tokenizer.json")["model"]["vocab"]
    widths = np.zeros(8192, dtype=np.int64)
    for token, idx in vocab.items():
        if idx < 8189:
            widths[idx] = len(token)
    rows = np.memmap(file, dtype="<u2", mode="r").reshape(-1, 513)
    return rows, widths

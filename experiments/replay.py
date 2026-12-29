"""Small matched WikiText-103 replay trial. Run from the project root."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("--deadline", type=int, required=True)
args = parser.parse_args()
manifest = json.loads(Path("baseline-manifest.json").read_text())


def verified(name, sha):
    path = args.data / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(name)
    return path


def rows(split):
    path = verified(split + ".rows", manifest[split]["sha256"])
    return np.memmap(path, dtype="<u2", mode="r").reshape(-1, 513)


def guard():
    if time.time() >= args.deadline:
        raise TimeoutError("Session deadline")


train, valid = rows("train"), rows("validation")
vocab = json.loads(
    verified("tokenizer.json", manifest["tokenizer_sha256"]).read_text()
)["model"]["vocab"]
width = np.zeros(8192, dtype=np.int32)
for token, index in vocab.items():
    width[index] = len(token)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(8192, 128)
        self.position = nn.Embedding(512, 128)
        self.layers = [
            nn.TransformerEncoderLayer(128, 4, 512, activation=nn.gelu)
            for _ in range(2)
        ]
        self.norm = nn.LayerNorm(128)

    def __call__(self, x):
        h = self.token(x) + self.position(mx.arange(512))
        for layer in self.layers:
            h = layer(h, mask="causal")
        return self.token.as_linear(self.norm(h))


def loss(model, x):
    return nn.losses.cross_entropy(model(x[:, :-1]), x[:, 1:]).mean()


def evaluate(model, data):
    nll = 0.0
    for i in range(0, len(data), 4):
        guard()
        batch = data[i : i + 4].astype(np.int32)
        values = nn.losses.cross_entropy(
            model(mx.array(batch[:, :-1])), mx.array(batch[:, 1:])
        )
        nll += np.array(values)[batch[:, 1:] < 8189].sum(dtype=np.float64)
    return float(nll / (math.log(2) * width[data[:, 1:]].sum()))


def sample(seed):
    rng = np.random.default_rng(seed)
    pool = rng.choice(len(train), 8192, replace=False)
    sizes = width[train[pool, 1:]].sum(axis=1)
    pairs = pool[np.argsort(sizes, kind="stable")].reshape(-1, 2)
    same = sizes[np.argsort(sizes, kind="stable")].reshape(-1, 2)
    pairs = rng.permutation(pairs[same[:, 0] == same[:, 1]])[:1024]
    first = rng.integers(2, size=1024)
    a, b = [pairs[np.arange(1024), col] for col in (first, 1 - first)]
    order = rng.permutation(1024)
    assert not np.intersect1d(a, b).size
    return a, a[order], b[order]


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def run(seed, arm, first, second):
    mx.random.seed(seed)
    model = Model()
    optimizer = optim.AdamW(learning_rate=0.002, weight_decay=0.01)
    grad = nn.value_and_grad(model, loss)
    mx.eval(model.parameters())
    start = time.time()
    for step, indices in enumerate(np.r_[first, second].reshape(-1, 4), 1):
        guard()
        value, gradients = grad(model, mx.array(train[indices].astype(np.int32)))
        optimizer.update(model, gradients)
        mx.eval(model.parameters(), optimizer.state, value)
        if step in (1, 128, 256, 384, 512):
            emit(
                seed=seed,
                arm=arm,
                step=step,
                loss=value.item(),
                elapsed=time.time() - start,
            )
    emit(
        seed=seed,
        arm=arm,
        params=sum(x.size for _, x in tree_flatten(model.parameters())),
        train_bytes=int(width[train[np.r_[first, second], 1:]].sum()),
        validation=evaluate(model, valid),
        familiar=evaluate(model, train[first[:64]]),
        elapsed=time.time() - start,
    )


if __name__ == "__main__":
    for seed in (11, 22, 33, 44):
        a, replay, fresh = sample(seed)
        for name, ids in (("replay", replay), ("fresh", fresh)):
            run(seed, name, a, ids)

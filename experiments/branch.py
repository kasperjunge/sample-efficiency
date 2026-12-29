"""E002. Same data argument and deadline as replay.py."""

import hashlib
import time

from mlx.utils import tree_flatten, tree_map
from replay import (
    Model,
    emit,
    evaluate,
    guard,
    loss,
    mx,
    nn,
    np,
    optim,
    sample,
    train,
    valid,
    width,
)


def make():
    return Model(), optim.AdamW(learning_rate=0.002, weight_decay=0.01)


def fit(model, opt, rows):
    step = nn.value_and_grad(model, loss)
    for indices in rows.reshape(-1, 4):
        guard()
        value, gradients = step(model, mx.array(train[indices].astype(np.int32)))
        opt.update(model, gradients)
        mx.eval(model.parameters(), opt.state, value)


def metrics(model, first, independent=None, cutoff=16):
    counts = np.bincount(train[first, 1:].ravel(), minlength=8192)
    losses = []
    for i in range(0, len(valid), 4):
        guard()
        batch = mx.array(valid[i : i + 4].astype(np.int32))
        losses.append(
            np.array(nn.losses.cross_entropy(model(batch[:, :-1]), batch[:, 1:]))
        )
    y = valid[:, 1:]
    bits = np.concatenate(losses).astype(np.float64) / np.log(2)
    content = y < 8189
    rare = counts[y] <= cutoff

    def score(mask):
        return float(bits[mask].sum() / width[y[mask]].sum())

    result = {
        "validation": score(content),
        "rare": score(content & rare),
        "common": score(content & ~rare),
        "rare_share": float(width[y[content & rare]].sum() / width[y].sum()),
        "familiar": evaluate(model, train[first[:64]]),
    }

    if independent is not None:
        alt = np.bincount(train[independent, 1:].ravel(), minlength=8192)[y] <= cutoff
        result.update(
            independent_rare=score(content & alt),
            independent_common=score(content & ~alt),
        )
    return result


def fingerprint(model, opt):
    h = hashlib.sha256()
    for name, val in sorted(tree_flatten([model.parameters(), opt.state])):
        h.update(name.encode())
        h.update(np.asarray(val).tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    for seed in range(101, 107):
        start = time.time()
        mx.random.seed(seed)
        first, replay, fresh = sample(seed)
        assert np.array_equal(
            width[train[replay, 1:]].sum(axis=1), width[train[fresh, 1:]].sum(axis=1)
        )
        base, adam = make()
        fit(base, adam, first)
        checkpoint = fingerprint(base, adam)
        emit(seed=seed, arm="base", checkpoint=checkpoint, **metrics(base, first))
        arms = [("replay", replay), ("fresh", fresh), ("replica", fresh)]
        i = (seed - 101) % 3
        for name, ids in arms[i:] + arms[:i]:
            model, opt = make()
            model.update(tree_map(lambda x: x, base.parameters()))
            opt.state = tree_map(lambda x: x, adam.state)
            assert fingerprint(model, opt) == checkpoint
            fit(model, opt, ids)
            assert fingerprint(base, adam) == checkpoint
            emit(
                seed=seed,
                arm=name,
                checkpoint=checkpoint,
                **metrics(model, first),
                train_bytes=int(width[train[np.r_[first, ids], 1:]].sum()),
                elapsed=time.time() - start,
            )

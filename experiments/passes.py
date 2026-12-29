"""E004. Compare repeated passes against disjoint matched batches."""

from branch import fingerprint, fit, make, metrics
from mlx.utils import tree_map
from replay import emit, mx, np, train, width


def groups(seed):
    rng = np.random.default_rng(seed)
    pool = rng.choice(len(train), 16384, replace=False)
    sizes = width[train[pool, 1:]].sum(axis=1)
    order = np.argsort(sizes, kind="stable").reshape(-1, 4)
    matched = order[np.ptp(sizes[order], axis=1) == 0]
    ids = pool[rng.permutation(matched)[:512]]
    assert ids.shape == (512, 4) and len(np.unique(ids)) == 2048
    return rng.permuted(ids, axis=1).T, pool


for seed in range(201, 205):
    mx.random.seed(seed)
    batches, pool = groups(seed)
    rng = np.random.default_rng(seed + 1000)
    independent = rng.choice(
        np.setdiff1d(np.arange(len(train)), pool), 512, replace=False
    )
    orders = [rng.permutation(512) for _ in range(3)]
    first = batches[0]
    size = int(width[train[first, 1:]].sum())
    base, adam = make()
    fit(base, adam, first)
    checkpoint = fingerprint(base, adam)
    emit(
        seed=seed,
        arm="base",
        epoch=1,
        train_bytes=size,
        checkpoint=checkpoint,
        **metrics(base, first, independent, 8),
    )
    arms = ["fresh", "replay"]
    if seed % 2:
        arms.reverse()
    for arm in arms:
        model, opt = make()
        model.update(tree_map(lambda x: x, base.parameters()))
        opt.state = tree_map(lambda x: x, adam.state)
        assert fingerprint(model, opt) == checkpoint
        for epoch, order in enumerate(orders, 2):
            rows = batches[epoch - 1] if arm == "fresh" else first
            assert np.array_equal(
                width[train[rows, 1:]].sum(axis=1), width[train[first, 1:]].sum(axis=1)
            )
            fit(model, opt, rows[order])
            emit(
                seed=seed,
                arm=arm,
                epoch=epoch,
                train_bytes=epoch * size,
                checkpoint=checkpoint,
                **metrics(model, first, independent, 8),
            )
        assert fingerprint(base, adam) == checkpoint

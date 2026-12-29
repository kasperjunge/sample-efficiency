"""Reconstruct selected probes and explore exact n-gram overlap after launch."""

import json

import numpy as np

from experiments.E032 import run as previous
from experiments.E033.run import CONFIG, groups, select
from sample_efficiency.data import dataset

from .analyze import estimate
from .verify import paired, read


def grams(row, n):
    return {tuple(row[i : i + n]) for i in range(len(row) - n + 1)}


def main():
    rows, _ = dataset("train")
    common = set(
        np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:].tolist()
    )
    rng = np.random.default_rng(CONFIG["seed"])
    batches = groups(rows, rng)
    assert not np.intersect1d(previous.groups(rows), batches).size
    records = read()
    subsets = {2: [], 3: []}
    for r, batch in zip(records, batches, strict=True):
        windows = rows[batch, :129]
        pair, probes, orders, sim = select(windows, common, rng)
        np.testing.assert_array_equal(batch[[0, *pair]], r["rows"])
        np.testing.assert_array_equal(orders, r["orders"])
        np.testing.assert_allclose(sim, r["similarity"], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(np.sort(probes[0, 1:]), np.sort(probes[1, 1:]))
        for source, update in zip(windows[pair], r["updates"], strict=True):
            for probe in probes:
                assert np.isin(probe[1:], source).sum() == update["shared_count"]
            n = update["shared_count"]
            if 0 < n < 128:
                np.testing.assert_allclose(
                    n * np.array(update["shared"])
                    + (128 - n) * np.array(update["absent"]),
                    128 * np.array(update["all"]),
                    atol=1e-13,
                )
            np.testing.assert_allclose(
                np.add(update["early"], update["late"]) / 2, update["all"], atol=1e-13
            )
        for n, effects in subsets.items():
            x, y = [grams(p, n) for p in probes]
            if all(
                len(src & x) == len(src & y)
                for src in (grams(row, n) for row in windows[pair])
            ):
                effects.append(paired(r))
    print(
        json.dumps(
            {n: estimate(v) if v else None for n, v in subsets.items()}, indent=2
        )
    )


if __name__ == "__main__":
    main()

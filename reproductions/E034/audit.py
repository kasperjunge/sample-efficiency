"""Recheck metadata against the original training rows without model execution."""

from itertools import pairwise

import numpy as np

from experiments.E032.run import cosine, features
from experiments.E034.design import pool
from sample_efficiency.data import dataset

from .verify import read


def main():
    rows, widths = dataset("train")
    ids, articles = pool(rows)
    lookup = dict(zip(ids, articles, strict=True))
    common = set(
        np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:].tolist()
    )
    for r in read():
        assert [lookup[i] for i in r["rows"]] == r["articles"]
        windows = rows[r["rows"], :129]
        np.testing.assert_array_equal(widths[windows[:, 1:]].sum(axis=1), r["bytes"])
        for j, probe in enumerate(windows[2:]):
            assert sum(t in common for t in probe[1:]) == r["common_counts"][j]
            pattern, words, freq = features(probe.tolist(), common)
            for i, source in enumerate(windows[:2]):
                p, w, f = features(source.tolist(), common)
                assert not w & words
                assert abs(cosine(p, pattern) - r["similarity"][i][j]) < 1e-14
                assert abs(cosine(f, freq) - r["common"][i][j]) < 1e-14
                assert (
                    len(set(pairwise(source)) & set(pairwise(probe)))
                    == r["bigrams"][i][j]
                )
                assert sum(t in f for t in probe[1:]) == r["shared"][i][j]
    print("All 512 passages and all 512 source-probe comparisons checked.")


if __name__ == "__main__":
    main()

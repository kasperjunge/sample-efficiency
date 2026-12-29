"""Reconstruct selected groups and count forbidden overlaps independently."""

import itertools

import numpy as np

from experiments.E036.design import alphabet, checks, design
from sample_efficiency.data import dataset

from .verify import read


def main():
    rows, widths = dataset("train")
    common = set(
        np.bincount(rows[:41616].ravel()).argsort(kind="stable")[-128:].tolist()
    )
    letters = alphabet()
    for r, g in zip(read(), itertools.islice(design(rows), 256), strict=True):
        assert g["rows"] == r["rows"] and g["articles"] == r["articles"]
        windows = rows[g["rows"], :129]
        np.testing.assert_array_equal(widths[windows[:, 1:]].sum(axis=1), r["bytes"])
        for k, v in checks(windows, common, letters).items():
            np.testing.assert_array_equal(r[k], v)
        for j, p in enumerate(windows[2:]):
            covered = np.zeros(128, dtype=bool)
            for i, s in enumerate(windows[:2]):
                encoded = [w[:-1].astype(np.int64) * 8192 + w[1:] for w in (s, p)]
                overlap = np.intersect1d(*encoded)
                alpha = [
                    v for v in overlap if v // 8192 in letters and v % 8192 in letters
                ]
                assert len(alpha) == r["pairs"][i][j]
                assert len(overlap) - len(alpha) == r["nonletter_pairs"][i][j]
                covered |= np.isin(encoded[1], alpha)
                assert not np.setdiff1d(np.intersect1d(s, p), list(common)).size
            assert covered.sum() == r["counts"]["completion"][j]
            assert (
                sum(t in letters and t in common for t in p[1:])
                == r["counts"]["frequent"][j]
            )
            assert sum(t not in letters for t in p[1:]) == r["counts"]["nonletter"][j]
    print("Verified 1024 passages and 1024 source-probe pairs.")


if __name__ == "__main__":
    main()

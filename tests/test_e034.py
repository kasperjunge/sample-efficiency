import random
import unittest

import numpy as np

from experiments.E034.design import articles
from experiments.E034.run import summarise


class DesignTests(unittest.TestCase):
    def test_inverse_shuffle(self):
        rows = [[8189, 2], [2, 5], [8189, 8], [8, 9], [9, 0]]
        order = list(range(5))
        random.Random(123).shuffle(order)
        np.testing.assert_array_equal(
            articles(np.array(rows)[order]), np.array([1, 1, 2, 2, 2])[order]
        )
        rows[1][0] = 42
        with self.assertRaises(ValueError):
            articles(np.array(rows)[order])

    def test_split(self):
        x = np.array([[1.0, 1.0], [3.0, 5.0], [4.0, 2.0]])
        s = summarise(x, x * 0, np.array([[True, False], [False, True]]))
        self.assertEqual(s["common"], [3, 2])
        self.assertEqual(s["uncommon"], [5, 4])

    def test_difference_and_subsets(self):
        from reproductions.E034.analyze import estimate
        from reproductions.E034.verify import contrast

        r = {
            "updates": [
                {"all": [3.0, 1.0], "common": None},
                {"all": [7.0, 9.0], "common": None},
            ]
        }
        self.assertEqual(contrast(r), 2.0)
        self.assertIsNone(contrast(r, "common"))
        self.assertIsNone(estimate([None]))
        self.assertEqual(estimate([2.0, 2.0, None])["ci"], [2.0, 2.0])

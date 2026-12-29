import unittest

import numpy as np

from experiments.E036.design import choose, completion_mask, pairs


class DesignTests(unittest.TestCase):
    def test_crossed_pairing(self):
        edges = [
            (10, 0, 1, 1, 0),
            (11, 1, 0, 2, 1),
            (12, 1, 0, 1, 0),
            (12, 3, 4, 1, 0),
            (14, 4, 3, 1, 0),
            (15, 0, 1, 1, 0),
        ]
        self.assertEqual(list(choose(edges, 1, True)), [[12, 10, 1, 0]])

    def test_shared_mask(self):
        w = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 5, 6], [4, 5, 3, 4]])
        mask = completion_mask(w, set(range(1, 8)))
        np.testing.assert_array_equal(mask, [[True, False, True], [False, False, True]])
        np.testing.assert_array_equal(
            mask, completion_mask(w[[1, 0, 2, 3]], set(range(1, 8)))
        )

    def test_distinct_pairs(self):
        self.assertEqual(pairs([1, 2, 1, 2, 3], {1, 2}), ({(1, 2), (2, 1)}, {(2, 3)}))

    def test_contributions_use_full_denominator(self):
        from reproductions.E036.analyze import contribution

        r = {
            "updates": [{"completion": [3.0, 0.0]}, {"completion": [1.0, 4.0]}],
            "counts": {"completion": [2, 1]},
        }
        self.assertEqual(contribution(r, "completion"), 8 / 256)

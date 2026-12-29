import unittest

import numpy as np

from experiments.E037.design import positions
from experiments.E037.run import check


class Matching(unittest.TestCase):
    def test_control_excludes_either_shared_pair(self):
        self.assertEqual(
            positions([1, 2, 3, 2, 4, 2, 5, 2], {(1, 2), (3, 2)}, {(4, 2)}, 1, 2),
            ([0], [6]),
        )

    def test_frequencies(self):
        w = np.array([[0, 1, 2, 3, 0], [0, 2, 3, 1, 0], [0, 1, 2, 2, 0]])
        g = {"pair": [1, 2], "counts": [1, 1], "focus": [1], "other": [2]}
        check(w, g)
        w[1, 2] = 2
        with self.assertRaises(ValueError):
            check(w, g)

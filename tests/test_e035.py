import unittest
from unittest.mock import patch

import numpy as np

from experiments.E035.design import alphabet, checks, exclusions, patterns


class DesignTests(unittest.TestCase):
    def test_patterns(self):
        word, other = patterns([1, 4, 3, 7, 8, 9], {1, 3}, {1, 4, 3, 8, 9})
        self.assertIn((1, -1, 3), word)
        self.assertIn((-1, 3, -1), other)
        self.assertNotIn((-1, -1, -1), other)

    def test_forbidden(self):
        common = {1, 2, 3}
        a = exclusions([1, 2, 4], common)
        self.assertFalse(a & exclusions([2, 1, 3], common))
        self.assertTrue(a & exclusions([1, 2, 3], common))
        self.assertTrue(a & exclusions([4, 3, 2], common))
        with self.assertRaisesRegex(ValueError, "bigram"):
            checks(
                np.array([[1, 2, 4], [2, 1, 5], [1, 2, 6], [1, 3, 7]]), common, common
            )

    @patch("experiments.E035.design.read")
    def test_alphabet(self, read):
        read.return_value = {
            "model": {"vocab": {"ĠThe": 0, "Ġ.": 1, "s": 2, "ĠĊ": 3, "Ġ1": 4}}
        }
        self.assertEqual(alphabet(), {0, 2})

    def test_analysis(self):
        from reproductions.E035.analyze import estimate
        from reproductions.E035.verify import contrast

        r = {
            "updates": [
                {"all": [3.0, 1.0], "uncommon": [None, 1.0]},
                {"all": [7.0, 9.0], "uncommon": [None, 2.0]},
            ]
        }
        self.assertEqual(contrast(r), 2.0)
        self.assertIsNone(contrast(r, "uncommon"))
        self.assertEqual(estimate([2.0, 2.0, None])["ci"], [2.0, 2.0])

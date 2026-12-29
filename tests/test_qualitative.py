import unittest

import numpy as np

from experiments.reviews.E032_E036 import effect, panel, reconstruct


class QualitativeReviewTests(unittest.TestCase):
    def test_paired_contrast_cancels_uniform_source_advantage(self):
        record = {"updates": [{"all": [8, 8]}, {"all": [2, 2]}]}
        self.assertEqual(effect(record), 0)
        record["updates"][1]["all"][1] += 4
        self.assertEqual(effect(record), 2)

    def test_panel_keeps_random_and_selected_cases_separate(self):
        records = [
            {
                "updates": [
                    {"all": [i, 0], "completion": [-i, 0]},
                    {"all": [0, 0], "completion": [0, 0]},
                ]
            }
            for i in range(11)
        ]
        selected = panel(36, records)
        self.assertEqual(selected, panel(36, records))
        self.assertEqual(len(set(selected[:3])), 3)
        self.assertEqual(selected[3:], [5, 10, 0, 0, 10])

    def test_shuffle_preserves_first_token_and_reorders_four_token_blocks(self):
        rows = np.arange(3 * 129).reshape(3, 129)
        record = {
            "rows": [0, 1, 2],
            "orders": [list(range(32)), list(reversed(range(32)))],
        }
        a, b = reconstruct(33, record, rows)
        np.testing.assert_array_equal(a[1:], b[1:])
        np.testing.assert_array_equal(a[1], rows[0])
        np.testing.assert_array_equal(a[2, :5], [0, 125, 126, 127, 128])
        np.testing.assert_array_equal(np.sort(a[2]), rows[0])

import unittest

import numpy as np
import torch

from experiments.E032.run import features, probe, select


class TransferTests(unittest.TestCase):
    def test_patterns(self):
        a, b, c = features([1, 4, 3, 7, 8, 9], {1, 3})
        self.assertIn((1, -1, 3), a)
        self.assertNotIn((-1, -1, -1), a)
        self.assertFalse(b & c)

    def test_selection(self):
        rows = np.random.default_rng(42).integers(0, 200, (100, 35)).tolist()
        ids, s = select(rows, set(range(50)))
        self.assertEqual(len(set(ids)), 6)
        self.assertGreater(s[2, 0], s[3, 0])
        self.assertGreater(s[4, 1], s[5, 1])

    def test_restore(self):
        class Tiny(torch.nn.Embedding):
            def forward(self, x):
                return super().forward(x), None

        m = Tiny(4, 4)
        state = {"weight": m.weight.detach().clone()}
        ids = torch.tensor([[1, 2, 3], [2, 1, 3]])
        before, after, _ = probe(m, state, ids)
        self.assertLess(after[0], before[0])
        self.assertTrue(torch.equal(m.weight, state["weight"]))

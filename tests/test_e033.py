import unittest

import numpy as np
import torch

from experiments.E033.run import measure, select


class CrossTests(unittest.TestCase):
    def test_crossover(self):
        rng = np.random.default_rng(42)
        windows = rng.integers(0, 512, (513, 129))
        pair, probes, orders, sim = select(windows, set(range(128)), rng)
        self.assertNotEqual(*pair)
        self.assertGreater(sim[0, 0], sim[0, 1])
        self.assertGreater(sim[1, 1], sim[1, 0])
        for p, o in zip(probes, orders):
            self.assertEqual(p[0], windows[0, 0])
            self.assertFalse((np.diff(o) == 1).any())
            self.assertNotEqual(o[0], 0)
            np.testing.assert_array_equal(np.sort(p[1:]), np.sort(windows[0, 1:]))

        class Small(torch.nn.Embedding):
            def forward(self, x):
                return super().forward(x), None

        model = Small(512, 512)
        initial = {"weight": model.weight.detach().clone()}
        rec, _ = measure(model, initial, windows[pair], probes, "cpu")
        self.assertTrue(torch.equal(model.weight, initial["weight"]))
        for r in rec:
            self.assertGreater(r["self"], 0)
            n = r["shared_count"]
            np.testing.assert_allclose(
                np.array(r["all"]) * 128,
                np.array(r["shared"]) * n + np.array(r["absent"]) * (128 - n),
            )
        probes[1, 1] += 999
        with self.assertRaises(ValueError):
            measure(model, initial, windows[pair], probes, "cpu")


class AnalysisTests(unittest.TestCase):
    def test_order_and_source_offsets_cancel(self):
        from reproductions.E033.verify import paired

        record = {"updates": [{"all": [3.0, 7.0]}, {"all": [13.0, 17.0]}]}
        self.assertEqual(paired(record), 0)
        record["updates"][1]["all"][1] += 2
        self.assertEqual(paired(record), 1)
        record["updates"][1]["all"] = None
        self.assertIsNone(paired(record))

    def test_group_bootstrap(self):
        from reproductions.E033.analyze import estimate

        self.assertEqual(estimate([None, 1.0, 1.0, 1.0])["ci"], [1.0, 1.0])

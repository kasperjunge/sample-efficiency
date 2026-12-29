import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from pair import compare

from sample_efficiency.metrics import mixture
from sample_efficiency.model import Decoder, suffix
from sample_efficiency.train import initialize, optimizer, ordering, permute, rate


class PortTests(unittest.TestCase):
    def test_features(self):
        rows = np.array([[2, 1, 2, 3, 2, 1, 2, 3, 8189, 2, 3]])
        f = suffix(rows)[0]
        self.assertEqual(f[4, 6], 0.5)
        self.assertEqual(f[6, 1], 0.75)
        self.assertEqual(f[6, 6], 1.0)
        self.assertEqual(f[8:].sum(), 0.0)
        rows[0, 7:] = 77
        changed = suffix(rows)[0]
        torch.testing.assert_close(f[:7, :6], changed[:7, :6])
        self.assertEqual(changed[6, 6], 0.0)

    def test_gate_gradient(self):
        loss = torch.tensor([2.0, 5.0, 4.0], requires_grad=True)
        g = torch.tensor([0.1, 0.7, 0.0])
        q = torch.tensor([0.5, 0.0, 0.0])
        mixture(loss, g, q).sum().backward()
        p = (-loss.detach()).exp()
        torch.testing.assert_close(loss.grad, p / (p + g * q / (1 - g)))

    def test_pair_and_causality(self):
        a, b = Decoder(), Decoder(True)
        initialize(a, 42)
        initialize(b, 42)
        self.assertEqual(sum(p.numel() for p in b.parameters()), 26747909)
        for pa, pb in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(pa, pb))
        opt = optimizer(b)
        no_decay = {id(p) for p in opt.param_groups[1]["params"]}
        self.assertTrue(
            {id(b.gate.weight), id(b.embed.weight), id(b.norm.weight)} <= no_decay
        )
        x = torch.tensor([[3, 2, 1, 3, 2, 1]])
        with torch.no_grad():
            left, h = b(x)
            x[:, 4:] = 8
            right, _ = b(x)
            torch.testing.assert_close(left[:, :4], right[:, :4])
            torch.testing.assert_close(
                b.probability(h, torch.ones((1, 6, 7))), torch.full((1, 6), 0.05)
            )

    def test_schedules(self):
        for name in ["linear", "two-drop", "step"]:
            path = [rate(j, name) for j in range(2602, 3252)]
            self.assertAlmostEqual(sum(path), 0.107115)
            self.assertAlmostEqual(path[-1], 0.00003)
        self.assertAlmostEqual(650 * rate(2602, "mean"), 0.107115)
        self.assertEqual(rate(2601, "linear"), 0.0003)
        self.assertEqual(rate(3251, "constant"), 0.0003)

    def test_permutation(self):
        rows = np.array([[1, 2, 1, 2, 1, 3, 2, 1]])
        f = suffix(rows)
        weights = np.ones((1, 7), dtype=np.float32)
        positive = f[..., 6].numpy() > 0
        weights[positive] = np.linspace(0.1, 0.5, positive.sum())
        for arm in "DRK":
            result = permute(weights, arm, rows, f, np.random.default_rng(42))
            np.testing.assert_array_equal(np.sort(result), np.sort(weights))
            if arm == "K":
                np.testing.assert_array_equal(result[~positive], weights[~positive])
            if arm == "R":
                self.assertTrue((result[0, [0, 4]] == 1).all())

    @patch("sample_efficiency.train.read")
    def test_tail(self, read):
        read.return_value = {
            "fresh": {"indices": list(range(52016, 62416))},
            "replay": {"indices": list(range(10400))},
        }
        np.testing.assert_array_equal(ordering("fresh")[:41616], np.arange(41616))
        np.testing.assert_array_equal(ordering("replay")[41616:], np.arange(10400))
        self.assertEqual(len(set(ordering("fresh"))), 52016)
        self.assertEqual(len(set(ordering("replay"))), 41616)

    def test_optional_reference(self):
        def result(arm, **scores):
            return {
                "config": {
                    "arm": arm,
                    "seed": 42,
                    "schedule": "linear",
                    "tail": "original",
                    "prefix": False,
                    "device": "cpu",
                    "dtype": "float32",
                    "mlx_init": False,
                    "data": "fixture",
                },
                "targets": 26632192,
                "updates": [{"bytes": 105960372}] * 3251,
                "validation": scores,
            }

        a = result("A", raw=1.32, fixed=1.30)
        b = result("B", joint=1.29)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair = compare(42, a, b, root)
            self.assertAlmostEqual(pair["joint_gain"], 0.01)
            self.assertTrue(pair["direction_replicated"])
            self.assertIsNone(pair["delta_from_mlx"])
            self.assertIsNone(pair["close_endpoints"])
            ref = {"steps": {"3251": pair["bpb"]}}
            (root / "E020.json").write_text(json.dumps(ref))
            self.assertTrue(compare(42, a, b, root)["close_endpoints"])
            b["validation"]["joint"] = 1.31
            pair = compare(42, a, b, root)
            self.assertFalse(pair["close_endpoints"])
            self.assertFalse(pair["direction_replicated"])


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import torch
from model import Decoder, mixture, suffix
from train import initialize, optimizer, ordering, permute, rate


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

    def test_tail(self):
        self.assertEqual(len(set(ordering("fresh"))), 52016)
        self.assertEqual(len(set(ordering("replay"))), 41616)


if __name__ == "__main__":
    unittest.main()

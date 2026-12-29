import unittest
from itertools import product

import torch

from autoprecision import Option, PackedLinear, allocate, calibrate


class CoreTests(unittest.TestCase):
    def test_odd_nibble_and_sign(self):
        w = torch.tensor([[-7.0, 0.0, 7.0]])
        layer = PackedLinear(w, 4, 3)
        self.assertEqual(layer.nbytes, 6)
        torch.testing.assert_close(layer.unpack(), w)

    def test_padding_and_zero(self):
        for bits in (4, 8, 16):
            layer = PackedLinear(torch.zeros(3, 5), bits, 4)
            torch.testing.assert_close(layer(torch.ones(2, 5)), torch.zeros(2, 3))

    def test_int8_groups(self):
        w = torch.tensor([[127.0, -31.0, 0.5]])
        layer = PackedLinear(w, 8, 2)
        torch.testing.assert_close(layer.unpack(), w)
        self.assertEqual(layer.nbytes, 12)

    def test_salient_channel(self):
        w = torch.tensor([[0.01, 1.0]])
        x = torch.diag(torch.tensor([100.0, 1.0]))
        _, baseline = calibrate(w, x, steps=0)
        layer, loss = calibrate(w, x)
        self.assertLess(loss, baseline)
        torch.testing.assert_close(layer(x), x @ w.T)

    def test_allocator_against_exhaustive_search(self):
        layers = [[Option("a", 3, i), Option("b", 5, 0.1)] for i in range(1, 5)]
        for budget in range(12, 21):
            solution = allocate(layers, budget)
            self.assertLessEqual(sum(o.nbytes for o in solution), budget)
            optimum = min(
                sum(o.error for o in p)
                for p in product(*layers)
                if sum(o.nbytes for o in p) <= budget
            )
            self.assertAlmostEqual(sum(o.error for o in solution), optimum)

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            allocate([[Option("int4", 4, 0.5)]], 3)

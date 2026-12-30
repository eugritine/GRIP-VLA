"""Two-camera agreement and the geometry of the visual correction."""

import unittest

import torch

from grip_vla.online import decide
from grip_vla.projection import PhaseSpan
from grip_vla.reference import resolve


class Grounding(unittest.TestCase):
    def test_routing(self):
        support = torch.zeros(4, 10, dtype=torch.bool)
        support[0, 1] = True
        support[1:3, :2] = True
        words = torch.tensor([1, 1, 1, 1])
        nearest = torch.tensor([2, 0, 0, 0])
        keys, allowed, multi = resolve(support, words, nearest)
        self.assertEqual(keys.tolist(), [1, 0, 0, 0])
        self.assertEqual(allowed.tolist(), [True, True, True, False])
        self.assertEqual(multi.tolist(), [False, True, True, False])
        routes = [
            decide(row, 1, int(n), i == 1) for i, (row, n) in enumerate(zip(support, nearest))
        ]
        self.assertEqual([r["segmented"] for r in routes], [False, True, False, False])

    def test_visual_projection(self):
        gen = torch.Generator().manual_seed(42)

        def rand(*shape):
            return torch.randn(*shape, generator=gen)

        store = {"goals": rand(2, 512), "views": rand(2, 3, 2, 2048), "count": torch.ones(2, 3)}
        span = PhaseSpan(store)
        raw, reference = rand(2, 2, 2048), rand(2, 2, 2048)
        along, residual = span.split(raw, reference, torch.arange(2))
        torch.testing.assert_close(along + residual, reference - raw)
        projection = torch.bmm(span.basis, residual.flatten(1).unsqueeze(-1))
        self.assertLess(projection.abs().max().item(), 1e-5)

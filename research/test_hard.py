import unittest
import torch
from hard_negatives import hard_weights


class TestHard(unittest.TestCase):
    def test_never_upweight_partial_objects(self):
        areas = torch.zeros(6,1)
        areas[4:] = torch.tensor([[.1],[1.]])
        weights = hard_weights(torch.arange(6.).reshape(-1,1),areas)
        self.assertEqual(weights.tolist(),[1,1,1,4,1,1])

import unittest
import torch
from object_reader import average_precision


class RankingTests(unittest.TestCase):
    def test_ties_score_prevalence(self):
        truth = torch.tensor([True,False,False,True])
        self.assertEqual(average_precision(torch.ones(4),truth),.5)
        self.assertEqual(average_precision(truth.float(),truth),1.)

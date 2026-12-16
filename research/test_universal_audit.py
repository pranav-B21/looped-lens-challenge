import unittest

import torch
from photo_eval import colours
from universal_audit import summary, votes
from universal_reader import edit


class AuditChecks(unittest.TestCase):
    def test_ties_and_absence(self):
        self.assertEqual(votes([torch.tensor([0,0,-1,1]),torch.tensor([1,-1,-1,1])]).tolist(),
                         [-1,0,-1,1])

    def test_only_clean_negatives_count(self):
        areas = torch.zeros(16,5)
        areas[0,:2] = .3
        areas[1,0] = .10
        prediction = torch.full((16,), -1)
        prediction[:3] = 1
        result = summary(prediction, areas>=.20, areas)
        self.assertEqual((result["right"],result["negative"],result["false"]),(1,14,1))

    def test_colour_abstention(self):
        rgb = torch.full((3,40,40,3), 117, dtype=torch.uint8)
        rgb[0] = 0
        rgb[1] = 255
        self.assertEqual(colours(rgb).tolist(),[4,5,-1])

    def test_each_row_is_independent(self):
        weights = torch.randn(12,5),torch.randn(5),torch.randn(5,12)
        h = torch.randn(4,12)
        torch.testing.assert_close(edit(h,weights)[1],edit(h[1],weights))

import unittest
import torch
from round3_eval import correction, photo_score
from visual_eval import BASE


class TestValidation(unittest.TestCase):
    def test_identity_and_shrinkage(self):
        h = torch.tensor([3., 4.],dtype=torch.bfloat16)
        A = torch.zeros(2,2)
        b = torch.tensor([.1,.3])
        B = torch.eye(2)
        f = correction((A,b,B),shrink=.15)
        original = correction((A,b,B),strength=0.)
        torch.testing.assert_close(f(h)-original(h),torch.tensor([0.,.0375]))
        torch.testing.assert_close(f(h),f(h.repeat(3,1))[2])

    def test_unknown_categories_and_negative_tiles(self):
        areas = torch.zeros(16,8)
        areas[0,0] = .2
        areas[1,5] = .7
        areas[2,1] = .1
        lines = {v:[["cat","person"]]*16 for v in BASE}
        short = photo_score([dict(areas=areas)],lines,5)
        full = photo_score([dict(areas=areas)],lines,8)
        self.assertEqual((short["right"],short["negative"],short["false"]),(1,14,14))
        self.assertEqual((full["right"],full["negative"],full["wrong"]),(1,13,1))

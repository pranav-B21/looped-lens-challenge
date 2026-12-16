import unittest
from visual_eval import BASE, REFERENCE, TEST, metrics, unit
from visual_pilot import fixtures, VISITS
import torch


class VisualTests(unittest.TestCase):
    def test_no_duplicate_images_across_splits(self):
        images = list(fixtures())
        train = {im.tobytes() for g, _, im, _, _ in images if g in REFERENCE}
        test = {im.tobytes() for g, _, im, _, _ in images if g in TEST}
        self.assertEqual((len(train), len(test)), (16, 16))
        self.assertFalse(train & test)
        self.assertTrue(set(BASE).issubset(VISITS))

    def test_order_ties_and_all_patches(self):
        rows = [dict(image="a", intermediate=c, options=["red", "blue"]) for c in ("red", "blue")]
        lines = {44: [[" red"], ["Red", "blue"]], 45: [["x"], ["blue"]]}
        score = metrics(rows, lines)
        self.assertEqual((score["top10"], score["top1"]), (.75, .5))
        self.assertEqual((score["correct"], score["wrong"], score["abstain"]), (2, 1, 1))
        self.assertEqual((score["passed"], score["all_patches"]), (1, 0))
        with self.assertRaises(ValueError):
            metrics(rows, {44: [["red"]]})

    def test_zero_state(self):
        self.assertTrue(torch.isfinite(unit(torch.zeros(2, 3))).all())

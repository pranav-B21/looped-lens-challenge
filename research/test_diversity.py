import unittest
import torch

from r6_diversity import diverse, groups


class Tests(unittest.TestCase):
    def test_highest_ranked_variant_wins(self):
        words = [" Blue", "Blue", "blue"] + list("abcdefghijkl")
        ranked = torch.arange(len(words))[None]
        space = diverse(ranked, groups(words, False))
        case = diverse(ranked, groups(words, True))
        self.assertEqual(space[0].tolist(), [0] + list(range(2, 11)))
        self.assertEqual(case[0].tolist(), [0] + list(range(3, 12)))

    def test_backfill_stays_ranked(self):
        ranked = torch.arange(20)[None]
        self.assertEqual(diverse(ranked, torch.zeros(20, dtype=torch.long))[0].tolist(), list(range(10)))

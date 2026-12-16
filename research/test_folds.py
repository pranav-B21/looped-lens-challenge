import unittest
from bridge_folds import sample, EXCLUDE


class TestFolds(unittest.TestCase):
    def test_fixed_sample_excludes_related_families(self):
        rows = [dict(family=f) for f in ("arith1","arith2","sport","country") for _ in range(600)]
        ids = sample(rows, EXCLUDE["arith2"])
        self.assertEqual(len(set(ids)),1024)
        self.assertFalse({rows[i]["family"] for i in ids} & EXCLUDE["arith2"])
        self.assertEqual(ids,sample(rows,EXCLUDE["arith2"]))

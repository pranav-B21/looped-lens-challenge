import unittest
import torch
from balanced_objects import class_weights


class TestBalance(unittest.TestCase):
    def test_rescale_only_positive_tiles(self):
        y = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,0.]])
        self.assertEqual(class_weights(y).tolist(),[.75,.75,1.5,1.])
        with self.assertRaises(ValueError):
            class_weights(y[:2])

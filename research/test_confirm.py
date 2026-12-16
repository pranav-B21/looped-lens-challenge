import unittest
import torch
from confirm_reader import projected
from crossfit_reader import folds


class CandidateChecks(unittest.TestCase):
    def test_images_do_not_straddle_folds(self):
        ids = folds(42*16).reshape(42,16)
        self.assertTrue((ids==ids[:,:1]).all())
        self.assertEqual(ids[:,0].bincount().tolist(),[7]*6)

    def test_subthreshold_is_exact_identity(self):
        x = torch.randn(10,8).bfloat16()
        params = dict(A=torch.zeros(8,3),B=torch.ones(3,8),bias=torch.ones(3)*.4,threshold=.44)
        self.assertTrue(torch.equal(projected(x,params),x))
        params["bias"][1] = .8
        out = projected(x,params)
        self.assertEqual(out.dtype,x.dtype)
        self.assertTrue((out>x).all())
        self.assertTrue(torch.equal(out[0],projected(x[0],params)))

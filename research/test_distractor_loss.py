import unittest
import torch
from distractor_loss import objective


class DistractorTests(unittest.TestCase):
    def test_wrong_option_costs_more_than_unrelated_token(self):
        gold = torch.tensor([[True,False,False]])
        options = torch.tensor([[True,True,False]])
        scores = torch.tensor([[1.,2.,0.]],requires_grad=True)
        loss = objective(scores,gold,options)
        self.assertGreater(loss.item(),objective(scores[:,[0,2,1]],gold,options).item())
        loss.backward()
        self.assertLess(scores.grad[0,0].item(),0.)
        self.assertGreater(scores.grad[0,1].item(),0.)

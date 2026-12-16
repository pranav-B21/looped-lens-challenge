"""Emphasize training backgrounds with high scores from the frozen round-two reader."""
import torch
from photo_cache import load_photos
from round3_eval import Head, compare, controls, correction, fit, solve, training, unit


def hard_weights(scores, areas):
    negative = (areas.amax(1)==0).nonzero().flatten()
    hardest = scores[negative].amax(1).topk(len(negative)//4).indices
    weights = torch.ones(len(areas))
    weights[negative[hardest]] = 4.
    return weights


if __name__ == "__main__":
    head = Head()
    x, areas = training()
    A,b,_ = fit(head,load_photos("train"),controls())
    scores = unit(x)/x.size(1)**.5 @ A + b
    weights = hard_weights(scores,areas)
    print("Upweighted",int((weights>1).sum()),"of",len(x))
    compare({"hard":correction(solve(head,x,areas,weights))},head,"hard-negatives")

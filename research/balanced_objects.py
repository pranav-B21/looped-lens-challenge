"""Compare ordinary and class-balanced ridge with all eight label masks."""
import torch
from photo_eval import inputs
from round3_eval import Head, compare, correction, solve
from round3_photos import load_split


def class_weights(areas):
    y = (areas>=.2).float()
    counts = y.sum(0)
    if (counts==0).any():
        raise ValueError("Absent training category")
    # Each class contributes the same mass, summed on multilabel patches.
    pos = y.any(1)
    w = (y/counts).sum(1)
    w[pos] *= pos.sum()/w.sum()
    w[~pos] = 1.
    return w


if __name__ == "__main__":
    head = Head()
    photos = load_split("train")
    x = inputs(photos,46)[:,0]
    areas = torch.cat([p["areas"] for p in photos])
    compare({"eight":correction(solve(head,x,areas)),
             "balanced":correction(solve(head,x,areas,class_weights(areas)))},head,"balanced")

"""Exploratory refit. Hold the original hash split, palette, penalty and labels fixed."""
import torch

from photo_cache import load_photos
from photo_eval import colours, inputs, score
from visual_eval import PALETTE, REFERENCE, load_cases, report, select, states
from visual_ridge import features, labels, ridge


def main():
    photos = load_photos("train")
    test = load_photos("test")
    ref = select(load_cases(), REFERENCE)
    y = torch.cat([colours(r["rgb"]) for r in photos])
    test_gold = torch.cat([colours(r["rgb"]) for r in test])
    classes = torch.arange(len(PALETTE))
    truth = test_gold[:,None] == classes
    train_y = (y[y>=0,None] == classes).float()
    synthetic_y = (labels(ref)[:,None] == classes).float()
    stats = {"label_counts":train_y.sum(0).tolist()}
    for source in ("block0","h","joint"):
        x = features(inputs(photos,44),source)[y>=0]
        z = features(inputs(test,44),source)
        extra = features(states(ref,44),source)
        for kind, fit, targets in (("photos",x,train_y),
                                    ("pooled",torch.cat([x,extra]), torch.cat([train_y,synthetic_y]))):
            pred = ridge(fit,targets,z).argmax(1)
            stats[source+"_"+kind] = score(pred,truth)
    print(stats["label_counts"], {k:v["correct"] for k,v in stats.items() if isinstance(v,dict)})
    report("photo-colour", stats)


if __name__ == "__main__":
    main()

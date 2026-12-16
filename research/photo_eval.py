"""Offline COCO pilot diagnostics. Pixel and polygon labels never enter inference."""
import numpy as np
import torch
from PIL import Image

from photo_cache import OBJECTS
from score import norm
from visual_eval import PALETTE


def colours(rgb):
    """Choose an eight-colour proxy only on patches with a clear pixel majority."""
    px = rgb.numpy().reshape(-1, 40, 3)
    hsv = np.array(Image.fromarray(px).convert("HSV")).reshape(-1,1600,3)
    h,s,v = hsv.transpose(2,0,1).astype(float)
    h *= 360/255
    chromatic = (s >= 100) & (v >= 95)
    tests = dict(red=chromatic & ((h < 15) | (h >= 345)),
                 blue=chromatic & (h >= 200) & (h < 255),
                 green=chromatic & (h >= 80) & (h < 155),
                 yellow=chromatic & (h >= 44) & (h < 68) & (v>=140),
                 black=v < 48, white=(v > 203) & (s < 38),
                 orange=chromatic & (h >= 15) & (h < 44) & (v>=160),
                 purple=chromatic & (h >= 255) & (h < 305))
    share = torch.tensor(np.stack([tests[k].mean(1) for k in PALETTE], axis=1))
    coverage, best = share.max(1)
    return best.masked_fill(coverage < .55, -1)


def inputs(photos, visit):
    return torch.cat([r["states"][visit] for r in photos]).float()


def objects(photos):
    return torch.cat([r["areas"] for r in photos]) >= .20


def score(pred, truth):
    """An exact top-one match to any positive label, averaged by patch and by photo."""
    if truth.ndim != 2 or len(pred) != len(truth) or len(pred) % 16:
        raise ValueError("Expected complete 4 by 4 grids")
    scored = truth.any(1)
    if not scored.any():
        raise ValueError("No eligible tiles")
    ok = truth[torch.arange(len(pred)), pred.clamp_min(0)] & (pred >= 0)
    counts = scored.view(-1,16).sum(1)
    hits = ok.view(-1,16).sum(1)
    def fraction(mask):
        return [int(mask.sum()),len(mask)]
    shifts = []
    for offset in range(1,16):
        alt = pred.view(-1,16).roll(offset,1).flatten()
        shifts.append(int((truth[torch.arange(len(alt)), alt.clamp_min(0)] & (alt >= 0)).sum()))
    return dict(n=int(scored.sum()), correct=int(ok.sum()), images=int((counts>0).sum()),
                macro=float((hits[counts>0]/counts[counts>0]).mean()), rotated=sum(shifts)/15,
                absent=int(((pred<0)&scored).sum()), by_image=list(zip(hits.tolist(),counts.tolist())),
                by_class=[fraction((pred==i)[truth[:,i]]) for i in range(truth.size(1))])


def word_ids(head, words):
    ids, owners = [], []
    for i, word in enumerate(words):
        for form in (word,word.title()," "+word," "+word.title()):
            tokens = head.tokenizer.encode(form, add_special_tokens=False)
            if len(tokens)==1 and tokens[0] not in ids:
                ids.append(tokens[0])
                owners.append(i)
        if i not in owners:
            raise ValueError(f"No token for {word}")
    return ids, torch.tensor(owners)


def first_named(lines, words=OBJECTS.values()):
    index = {w:i for i,w in enumerate(words)}
    return torch.tensor([next((index[norm(w)] for w in line if norm(w) in index), -1) for line in lines])

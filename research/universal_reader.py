"""One affine residual for every visit-46 input. No modality decision at inference."""
import torch
from paired_lens import DATA, load_46
from phase2_visits import compare
from photo_cache import OBJECTS, load_photos
from photo_eval import first_named, inputs, objects, score, word_ids
from score import read_jsonl
from visual_eval import Head, metrics, report, unit
from visual_ridge import ridge

# Restrict training labels to concepts with literal single-token names.
# The output vocabulary at evaluation remains the complete baseline vocabulary.
KEEP = [i for i,k in enumerate(OBJECTS) if k != 3]
WORDS = [list(OBJECTS.values())[i] for i in KEEP]


def fit(head, photos, control):
    x = unit(torch.cat([inputs(photos,46)[:,0], control]))
    y = torch.cat([objects(photos)[:,KEEP].float(), torch.zeros(len(control),len(KEEP))])
    # Solve the same centered ridge system as visual_ridge, in the dual.
    x = x / x.size(1)**.5
    center = x.mean(0)
    centered = x - center
    gram = centered @ centered.T
    coefficients = torch.linalg.solve(gram + .1*torch.eye(len(x)), y - y.mean(0))
    weight = centered.T @ coefficients
    bias = y.mean(0) - center @ weight
    if not torch.allclose(x @ weight + bias, ridge(x,y,x), atol=1e-4):
        raise ValueError("Ridge projection mismatch")
    # Fixed directions in pre-norm state space derived offline from the public head.
    ids, owners = word_ids(head, WORDS)
    directions = torch.stack([head.weight[ids][owners==i].mean(0)*head.gain for i in range(len(WORDS))])
    return weight, bias, unit(directions)


def edit(h, weights):
    weight, bias, directions = weights
    u = unit(h.float())
    return u + .125 * ((u / u.size(-1)**.5 @ weight + bias) @ directions)


def decode(h, head, weights):
    lines = []
    for batch in h.split(48):
        z = batch if weights is None else edit(batch,weights)
        lines.extend(head.decode(head.logits(z)))
    return lines


def main():
    head = Head()
    train = read_jsonl(DATA / "train/questions.jsonl")
    ids = torch.randperm(len(train),generator=torch.Generator().manual_seed(19))[:288]
    control = load_46("train",train)[ids]
    photos = load_photos("test")
    obj = objects(photos)[:,KEEP]
    weights = fit(head, load_photos("train"), control)
    result = {}
    for method, w in (("plain",None),("shared",weights)):
        lines = decode(inputs(photos,46)[:,0], head, w)
        row = {"objects":score(first_named(lines,WORDS),obj)}
        for part,path in (("dev","dev"),("heldout","proxy/questions/heldout")):
            qs = read_jsonl(DATA / path / "questions.jsonl")
            if {r["prompt"] for r in train} & {r["prompt"] for r in qs}:
                raise ValueError("Repeated training prompt")
            text = decode(load_46(part,qs), head, w)
            for bridge in (True,False):
                idx = [i for i,r in enumerate(qs) if (r["intermediate"] != r["answer"]) == bridge]
                if not idx:
                    continue
                subset = [qs[i] for i in idx]
                lines = [text[i] for i in idx]
                scores = metrics(subset,{46:lines})
                reads = {r["id"]:[dict(layer=46,tokens=t)] for r,t in zip(subset,lines)}
                macro,both,pairs,_ = compare(subset,reads,(46,))
                scores.update(macro=macro,both=both,pairs=pairs)
                row[part+("_bridge" if bridge else "_direct")] = scores
        print(method, {k:(s["correct"],s["n"],round(s["macro"],3)) for k,s in row.items()}, flush=True)
        result[method] = row
    report("universal",result)


if __name__ == "__main__":
    main()

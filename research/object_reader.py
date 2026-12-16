"""Six-object patch probe. Fit all tiles, including unlabelled backgrounds as negatives."""
import torch

from photo_cache import OBJECTS, VISITS, load_photos
from photo_eval import first_named, inputs, objects, score, word_ids
from visual_eval import Head, report
from visual_ridge import features, ridge


def average_precision(scores, truth):
    # Group tied predictions into one threshold.
    values, order = scores.sort(descending=True)
    ends = torch.cat([values[1:] != values[:-1], torch.tensor([True])])
    tp = truth[order].cumsum(0)[ends]
    total = torch.arange(1, len(order)+1)[ends]
    if tp[-1] == 0:
        raise ValueError("No positives")
    return float(((tp / total) * tp.diff(prepend=torch.zeros(1))).sum()/tp[-1])


def measure(scores, truth):
    result = score(scores.argmax(1), truth)
    ap = [average_precision(v, t) for v,t in zip(scores.T, truth.T)]
    result.update(ap=ap, mean_ap=sum(ap)/len(ap))
    return result


def main():
    train, test = load_photos("train"), load_photos("test")
    y, truth = objects(train).float(), objects(test)
    head = Head()
    # The tokenizer cannot express motorcycle in one token. Report a separate
    # five-category analysis dropping this approximate label entirely.
    words = ["bike" if k == 3 else w for k,w in OBJECTS.items()]
    keep = [i for i,w in enumerate(words) if w != "bike"]
    ids, owner = word_ids(head, words)
    out = {"frequency":measure(y.mean(0).expand(len(truth),-1),truth)}
    for v in VISITS:
        a, b = inputs(train,v), inputs(test,v)
        logits = head.logits(b[:,0])
        raw = torch.stack([logits[:,ids][:,owner==i].amax(1) for i in range(len(OBJECTS))],dim=1)
        lines = head.decode(logits)
        row = {"plain":score(first_named(lines,words),truth), "plain6":measure(raw,truth)}
        five = {"plain":score(first_named(lines,[words[i] for i in keep]),truth[:,keep]),
                "plain5":measure(raw[:,keep],truth[:,keep]),
                "frequency":measure(y[:,keep].mean(0).expand(len(truth),-1),truth[:,keep])}
        for source in ("h", "block0", "joint"):
            x,z = features(a,source), features(b,source)
            fitted = ridge(x,y,z)
            row[source] = measure(fitted,truth)
            five[source] = measure(fitted[:,keep],truth[:,keep])
        print(v, {k:(d["correct"],round(d.get("mean_ap",0),3)) for k,d in row.items()}, flush=True)
        out[v] = row
        out[f"five_{v}"] = five
    report("objects",out)


if __name__ == "__main__":
    main()

"""Frozen shared correction vs baseline across all 7 visits and negative examples."""
import torch
from paired_lens import DATA, load_46
from photo_cache import load_photos
from photo_eval import first_named, inputs, objects
from score import read_jsonl
from universal_reader import KEEP, WORDS, decode, fit
from visual_eval import BASE, Head, report


def votes(predictions, classes=len(WORDS)):
    counts = (torch.stack(predictions)[:,:,None] == torch.arange(classes)).sum(0)
    values, indices = counts.topk(2)
    return indices[:,0].masked_fill(values[:,0] == values[:,1], -1)


def summary(pred, truth, areas):
    # Ignore border patches in the conservative false-positive calculation.
    eligible = truth.any(1)
    negative = areas.max(1).values == 0
    ok = truth[torch.arange(len(pred)), pred.clamp_min(0)] & (pred>=0)
    fp = negative & (pred>=0)
    return dict(n=int(eligible.sum()), right=int(ok.sum()), wrong=int((eligible & ~ok & (pred>=0)).sum()),
                negative=int(negative.sum()), false=int(fp.sum()),
                missed=int((eligible & (pred<0)).sum()),
                per_photo=torch.stack([a.view(-1,16).sum(1) for a in (eligible,ok,negative,fp)],1).tolist())


def evaluate(photos, head, weights):
    truth = objects(photos)[:,KEEP]
    areas = torch.cat([p["areas"] for p in photos])[:,KEEP]
    raw = {v:first_named(decode(inputs(photos,v)[:,0],head,None),WORDS) for v in BASE}
    alt = dict(raw)
    alt[46] = first_named(decode(inputs(photos,46)[:,0],head,weights),WORDS)
    result = {}
    for name, pred in (("plain46",raw[46]), ("edit46",alt[46]),
                       ("plain7",votes(list(raw.values()))), ("edit7",votes(list(alt.values())))):
        result[name] = summary(pred,truth,areas)
    return result


def main():
    head = Head()
    train = read_jsonl(DATA / "train/questions.jsonl")
    ids = torch.randperm(len(train),generator=torch.Generator().manual_seed(19))[:288]
    weights = fit(head, load_photos("train"), load_46("train",train)[ids])
    audit = [torch.load(p,weights_only=True) for p in sorted(DATA.glob("audit-*.pt"))]
    seen = {p["sha"] for split in ("train","test","dev") for p in load_photos(split)}
    if len(audit)!=12 or len({p["sha"] for p in audit}-seen)!=12:
        raise ValueError("Expected 12 independent confirmation images")
    results = {}
    for split,photos in (("test",load_photos("test")), ("audit",audit)):
        results[split] = evaluate(photos,head,weights)
        print(split,{k:(s["right"],s["n"],s["wrong"],s["false"],s["negative"]) for k,s in results[split].items()},flush=True)
    rows = read_jsonl(DATA / "proxy/questions/heldout/questions.jsonl")
    x = load_46("heldout",rows)
    results["text_mentions"] = {k:int((first_named(decode(x,head,w),WORDS)>=0).sum())
                                for k,w in (("plain",None),("shared",weights))}
    report("audit",results)


if __name__ == "__main__":
    main()

"""Common offline evaluation. A method is a function of one visit-46 state."""
import torch

from paired_lens import DATA, load_46
from photo_cache import load_photos
from photo_eval import first_named, inputs, word_ids
from round3_photos import WORDS, load_split
from score import read_jsonl
from universal_audit import summary, votes
from universal_reader import KEEP, fit
from visual_eval import BASE, Head, metrics, report, unit


def controls():
    train = read_jsonl(DATA / "train/questions.jsonl")
    ids = torch.randperm(len(train),generator=torch.Generator().manual_seed(19))[:288]
    return load_46("train", train)[ids]


def training():
    old = load_photos("train")
    new = load_split("train")
    x = inputs(old+new,46)[:,0]
    old_area = torch.cat([p["areas"][:,KEEP] for p in old])
    areas = torch.cat([old_area] + [p["areas"][:,:5] for p in new])
    return x, areas


def solve(head, x, areas, sample_weights=None):
    """Regularized affine map with an unpenalized intercept and per-example weights."""
    ctrl = controls()
    count = areas.size(1)
    z = unit(torch.cat([x,ctrl])) / x.size(1)**.5
    y = torch.cat([(areas>=.2).float(),torch.zeros(len(ctrl),count)])
    if sample_weights is None:
        sample_weights = torch.ones(len(x))
    w = torch.cat([sample_weights,torch.ones(len(ctrl))])[:,None]
    assert len(w)==len(z) and (w>0).all()
    cx, cy = (w.T@z)/w.sum(), (w.T@y)/w.sum()
    centered = (z-cx)*w.sqrt()
    kernel = centered@centered.T
    A = centered.T@torch.linalg.solve(kernel+.1*torch.eye(len(z)),(y-cy)*w.sqrt())
    ids,owners = word_ids(head, WORDS[:count])
    B = unit(torch.stack([head.weight[ids][owners==i].mean(0)*head.gain for i in range(count)]))
    return A,(cy-cx@A).flatten(),B


def correction(params, strength=.25, shrink=None):
    A,b,B = params
    def adjust(h):
        u = unit(h.float())
        evidence = (u/u.size(-1)**.5)@A + b
        if shrink is not None:
            evidence = torch.relu(evidence-shrink)
        return u + strength*(evidence@B)
    return adjust


def read(head, x, method):
    result = []
    for batch in x.split(48):
        result.extend(head.decode(head.logits(method(batch))))
    return result


def photo_score(photos, lines, count):
    areas = torch.cat([p["areas"][:,:count] for p in photos])
    truth = areas>=.20
    pred = votes([first_named(lines[v],WORDS[:count]) for v in BASE], classes=count)
    result = summary(pred,truth,areas)
    result["class_hits"] = {k:[int(((pred==i)&truth[:,i]).sum()),int(truth[:,i].sum())]
                            for i,k in enumerate(WORDS[:count])}
    no_object = areas.view(-1,16,count).amax((1,2))==0
    result["empty_fp"] = int((pred.view(-1,16)[no_object]>=0).sum())
    result["empty_n"] = int(no_object.sum())*16
    return result


def compare(methods, head, name):
    photos = load_split("confirm")
    x = inputs(photos,46)[:,0]
    # Validate local decoding of a remote visit, including every confirmation patch.
    remote = torch.cat([r["check"] for r in photos])
    local = torch.cat([head.logits(b).topk(10).indices for b in inputs(photos,44)[:,0].split(48)])
    overlap = (local[:,:,None]==remote[:,None,:]).any(2).float().mean().item()
    if overlap < .90:
        raise ValueError("Local vocabulary projection failed")
    identity = lambda h:h
    reference = {v:read(head,inputs(photos,v)[:,0],identity) for v in BASE}
    results = {"overlap":overlap}
    methods = {"plain":identity,**methods}
    for key,method in methods.items():
        torch.testing.assert_close(method(x[0]),method(x[:2])[0],atol=1e-4,rtol=1e-4)
        lines = dict(reference)
        if key!="plain":
            lines[46] = read(head,x,method)
        results[key] = {str(n):photo_score(photos,lines,n) for n in (5,8)}
        print(key,[(r["right"],r["n"],r["wrong"],r["false"],r["negative"])
                   for r in results[key].values()],flush=True)
    for part,path in (("dev","dev"),("heldout","proxy/questions/heldout")):
        qs = read_jsonl(DATA / path / "questions.jsonl")
        text = load_46(part,qs)
        for key,method in methods.items():
            words = read(head,text,method)
            if key=="plain":
                base = words
            for bridge in (True,False):
                idx = [i for i,r in enumerate(qs) if (r["answer"]!=r["intermediate"])==bridge]
                if not idx:
                    continue
                lines = [words[i] for i in idx]
                stats = metrics([qs[i] for i in idx],{46:lines})
                stats["mentions"] = int((first_named(lines,WORDS)>=0).sum())
                stats["changed_top1"] = sum(words[i][0]!=base[i][0] for i in idx)
                results[key][part+("_bridge" if bridge else "_direct")] = stats
    report(name,results)


if __name__ == "__main__":
    head = Head()
    frozen = fit(head,load_photos("train"),controls())
    expanded = solve(head,*training())
    compare({"full":correction(frozen), "half":correction(frozen,.125),
             "retrained":correction(expanded)},head,"validation")

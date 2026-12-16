"""Keep the synthetic fit frozen. Read block 0 from real photo patches at visit 44."""
import torch
from photo_cache import load_photos
from photo_eval import colours, first_named, inputs, score, word_ids
from visual_eval import Head, PALETTE, REFERENCE, load_cases, report, select, states
from visual_ridge import features, labels, ridge


def main():
    head = Head()
    ref = select(load_cases(), REFERENCE)
    x = features(states(ref, 44), "block0")
    y = torch.nn.functional.one_hot(labels(ref),len(PALETTE)).float()
    train = load_photos("train")
    freq = torch.cat([colours(r["rgb"]) for r in train])
    common = torch.bincount(freq[freq>=0]).argmax()
    ids, owners = word_ids(head, PALETTE)
    result = {}
    for part in ("dev", "test"):
        photos = load_photos(part)
        z = inputs(photos,44)
        gold = torch.cat([colours(r["rgb"]) for r in photos])
        truth = gold[:,None] == torch.arange(len(PALETTE))
        pred = ridge(x,y,features(z,"block0")).argmax(1)
        logits = head.logits(z[:,0])
        remote = torch.cat([r["check"] for r in photos])
        overlap = (logits.topk(10).indices[:,:,None] == remote[:,None,:]).any(2).float().mean().item()
        if overlap < .90:
            raise ValueError("Local head check failed")
        results = dict(overlap=overlap, total=len(gold),
                       frozen=score(pred,truth), frequency=score(common.expand_as(pred),truth),
                       plain8=score(owners[logits[:,ids].argmax(1)],truth),
                       block8=score(owners[head.logits(z[:,1])[:,ids].argmax(1)],truth),
                       plain=score(first_named(head.decode(logits), PALETTE),truth))
        print(part, overlap, {k:v["correct"] for k,v in results.items() if isinstance(v,dict)},
              results["frozen"], flush=True)
        result[part] = results
    report("natural",result)


if __name__ == "__main__":
    main()

"""Independent replay and local checkpoint for the frozen thresholded reader."""
import hashlib

import torch
from safetensors.torch import load_file, save_file

from paired_lens import DATA, load_46
from photo_eval import inputs
from round3_eval import BASE, Head, correction, photo_score, read, solve, training
from round3_photos import load_fresh, load_split
from score import read_jsonl
from visual_eval import metrics, report

THRESHOLD = .4449404776096344


def projected(h, tensors):
    x = h.float()
    rms = (x.square().mean(-1,keepdim=True)+1e-6).sqrt()
    evidence = x/rms/x.size(-1)**.5 @ tensors["A"] + tensors["bias"]
    delta = torch.relu(evidence-tensors["threshold"]) @ tensors["B"]
    return (x + .25*rms*delta).to(h.dtype)


def checkpoint(head):
    A,b,B = solve(head,*training())
    params = dict(A=A.contiguous(),bias=b.contiguous(),B=B.contiguous(),
                  threshold=torch.tensor(THRESHOLD))
    path = DATA/"photo-reader-v1.safetensors"
    if path.exists():
        cached = load_file(str(path))
        for k,v in params.items():
            torch.testing.assert_close(cached[k],v,atol=1e-5,rtol=1e-5)
    else:
        save_file(params,str(path))
    return load_file(str(path)),hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    head = Head()
    weights,sha = checkpoint(head)
    print("Local checkpoint",sha,flush=True)
    def deploy(h):
        return projected(h.bfloat16(),weights).float()
    methods = {"offline":correction((weights["A"],weights["bias"],weights["B"]),shrink=THRESHOLD),
               "bf16":deploy}
    results = {"sha":sha}
    for split, photos in (("validation",load_split("confirm")),("fresh",load_fresh())):
        lines = {v:read(head,inputs(photos,v)[:,0],lambda h:h) for v in BASE}
        variants = {"plain":lines}
        x = inputs(photos,46)[:,0]
        for k,method in methods.items():
            torch.testing.assert_close(method(x[0]),method(x[:2])[0],atol=1e-5,rtol=1e-5)
            variants[k] = dict(lines)
            variants[k][46] = read(head,x,method)
        results[split] = {}
        for k,value in variants.items():
            stats = {str(n):photo_score(photos,value,n) for n in (5,8)}
            results[split][k] = stats
            print(split,k,[(v["right"],v["n"],v["wrong"],v["false"],v["negative"]) for v in stats.values()],flush=True)
    for split,path in (("dev","dev"),("heldout","proxy/questions/heldout")):
        rows = read_jsonl(DATA/path/"questions.jsonl")
        x = load_46(split,rows)
        raw = read(head,x,lambda h:h)
        new = read(head,x,deploy)
        for bridge in (True,False):
            idx = [i for i,q in enumerate(rows) if (q["answer"]!=q["intermediate"])==bridge]
            if not idx:
                continue
            group = split+("_bridge" if bridge else "_direct")
            results[group] = {"top1_changed":sum(raw[i][0]!=new[i][0] for i in idx),
                              "state_changed":int((deploy(x[idx])!=x[idx]).any(1).sum())}
            for k,tokens in (("plain",raw),("bf16",new)):
                results[group][k] = metrics([rows[i] for i in idx],{46:[tokens[i] for i in idx]})
    report("confirmation",results)


if __name__=="__main__":
    main()

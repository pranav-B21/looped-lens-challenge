"""Keep sample size fixed across three leave-domain-out evaluations at visit 46."""
import json
from statistics import mean

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from answer_lens import MODEL_ID, VOCAB
from distractor_loss import candidate_mask, contrast
from intermediate_pilot import evaluate, targets, unit
from paired_lens import DATA, load_46
from score import read_jsonl

EXCLUDE = {
    "arith2":{"arith1","arith2","word_problem","count","sequence"},
    "shift2":{"shift1","shift2","sequence"},
    "hop_country":{"country","hop_country","capital","hop_capital","language"},
}


def sample(rows, excluded):
    available = [i for i,r in enumerate(rows) if r["family"] not in excluded]
    if len(available)<1024:
        raise ValueError("Insufficient training examples")
    order = torch.randperm(len(available),generator=torch.Generator().manual_seed(914))
    return [available[i] for i in order[:1024]]


@torch.no_grad()
def scores(h, qs, head, gain, tok, model=None):
    if model is not None:
        h = model.state(h)
    return evaluate(h,qs,head,gain,tok)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID,local_files_only=True)
    rows, batches = [], []
    for part in ("train","broad"):
        q = read_jsonl(DATA/part/"questions.jsonl")
        batches.append(load_46(part,q))
        rows.extend(q)
    all_x = unit(torch.cat(batches))
    dev = read_jsonl(DATA/"dev/questions.jsonl")
    dev_x = unit(load_46("dev",dev))
    for key in ("prompt","id"):
        if {r[key] for r in rows} & {r[key] for r in dev}:
            raise ValueError("Overlap in "+key)
    w = load_file(str(DATA/"unembed.safetensors"))
    head,gain = w["unembed"][:VOCAB].float(),w["norm"].float()
    out = {}
    for family, exclude in EXCLUDE.items():
        idx = [i for i,q in enumerate(dev) if q["family"]==family and q["intermediate"]!=q["answer"]]
        if len(idx)!=60:
            raise ValueError(f"Unexpected {family} size")
        qs = [dev[i] for i in idx]
        z = dev_x[idx]
        result = {"plain":scores(z,qs,head,gain,tok)}
        for name, blocked in (("familiar",set()),("held",exclude)):
            subset = sample(rows,blocked)
            training = [rows[i] for i in subset]
            ids,mask = targets(tok,training)
            opts = candidate_mask(training,tok,ids)
            for seed in range(3):
                model = contrast(all_x[subset],ids,mask,opts,head,gain,seed)
                result[name+str(seed)] = scores(z,qs,head,gain,tok,model)
                if blocked:
                    with torch.no_grad():
                        weak = z + .25*(model.state(z)-z)
                    result["weak"+str(seed)] = scores(weak,qs,head,gain,tok)
        out[family] = result
        print(family,{k:round(mean(s["correct"] for n,s in result.items() if n.startswith(k)),2)
                      for k in ("plain","familiar","held","weak")},flush=True)
    (DATA/"bridge-folds.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()

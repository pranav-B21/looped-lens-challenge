"""Verify the candidate entry with the frozen local checkpoint, no external calls."""
from pathlib import Path
import io
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from confirm_reader import projected
from paired_lens import DATA, load_46
from photo_eval import inputs
from round3_eval import photo_score, read
from round3_photos import load_fresh, load_split
from score import read_jsonl
from visual_eval import BASE, Head, ROOT, lenses, report

sys.path.insert(0,str(ROOT))
from runner.lens import load_entry


def main():
    function, visits = load_entry(ROOT / "submission/submission.yaml")
    assert tuple(visits)==BASE and function=="lenses.shared_lens"
    path = DATA/"photo-reader-v1.safetensors"
    weights = load_file(str(path))
    visual = inputs(load_split("confirm")+load_fresh(),46)[:,0]
    text = load_46("heldout",read_jsonl(DATA/"proxy/questions/heldout/questions.jsonl"))
    states = torch.cat([visual,text]).bfloat16()
    expected = torch.stack([projected(h,weights) for h in states])
    batch = projected(states,weights)
    lenses._weights = None
    with patch("urllib.request.urlopen", return_value=io.BytesIO(path.read_bytes())) as get:
        actual = torch.stack([lenses._edit(h) for h in states])
        assert get.call_count==1
    if not torch.equal(expected, actual):
        raise ValueError("Entry differs from the frozen reader")
    head = Head()
    model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(norm=lambda x:x)),
                            lm_head=head.logits)
    changed = (states!=actual).any(1).nonzero().flatten()
    checks = 0
    for i in [int(changed[0]),len(states)-1]:
        for v in visits:
            ids = lenses.shared_lens(model,states[i],torch.empty(0,2304),v)
            baseline = lenses._top(head.logits(expected[i] if v==46 else states[i]))
            if ids.shape!=(10,) or not torch.equal(ids,baseline) or ids.max()>=lenses.VOCABULARY:
                raise ValueError("Token contract failed")
            checks += 1
    result = dict(states=len(states),changed=len(changed),lines_checked=checks,
                  file_bytes=path.stat().st_size,fetches=get.call_count)
    result["batch_rounding_differences"] = int((batch!=actual).sum())
    for part,photos in (("validation",load_split("confirm")),("fresh",load_fresh())):
        lines = {v:read(head,inputs(photos,v)[:,0],lambda h:h) for v in BASE}
        edited = torch.stack([lenses._edit(h) for h in inputs(photos,46)[:,0].bfloat16()])
        lines[46] = read(head,edited.float(),lambda h:h)
        result[part] = {}
        for n in (5,8):
            r = photo_score(photos,lines,n)
            result[part][n] = [r["right"],r["wrong"],r["false"]]
    print(result)
    report("candidate-check",result)


if __name__=="__main__":
    main()

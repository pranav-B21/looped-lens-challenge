"""Fixed vocabulary groups, same ranking policy at each visit. Offline only."""
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "r5-validation/research"))
from r5_eval import DATA, MODEL, VISITS, checkpoint, panel, photo_scores, text_scores
from r4_audit import candidate, lenses, vocabulary
from r4_refit import project


def groups(words, lower):
    ids = {}
    result = []
    for w in words:
        key = w.strip()
        if lower:
            key = key.lower()
        result.append(ids.setdefault(key, len(ids)))
    return torch.tensor(result)


def diverse(ranked, group):
    # Keep the highest-ranked spelling of each group. Backfill with the
    # highest unused tokens if there are fewer than ten groups in the pool.
    keys = group[ranked]
    first = ~(keys[:, :, None] == keys[:, None, :]).tril(-1).any(2)
    positions = torch.arange(ranked.shape[1])
    priority = positions + (~first)*ranked.shape[1]
    keep = priority.topk(10, largest=False).indices.sort(1).values
    return ranked.gather(1, keep)


def pool(x, weights):
    result = []
    for h in x.float().split(96):
        u = h * (h.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        scores = ((u * weights["norm"].float()).bfloat16().float() @ weights["head"]).bfloat16().float()
        scores[:, lenses._junk(x.device)] = -torch.inf
        raw = scores.topk(10).indices
        scores.scatter_(1, raw, -torch.inf)
        result.append(torch.cat([raw, scores.topk(30).indices], dim=1))
    return torch.cat(result)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    names, rows, qs, states, _ = panel()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    words = tok.batch_decode([[i] for i in range(lenses.VOCABULARY)])
    owners = vocabulary(names)
    areas = torch.cat([r["areas"] for r in rows])
    w = load_file(str(DATA / "unembed.safetensors"))
    w["head"] = w.pop("unembed")[:lenses.VOCABULARY].float().T
    v1, params = candidate(), checkpoint()
    all_ids = []
    for i, v in enumerate(VISITS):
        x = states[:, i]
        if v == 24:
            x = torch.stack([project(h, params) for h in x])
        if v == 46:
            x = torch.stack([v1(h) for h in x])
        all_ids.append(pool(x, w))
    ranked = torch.stack(all_ids)
    raw = ranked[:, :, :10]
    report = {}
    for variant in ("spaces", "spaces_case"):
        group = groups(words, variant == "spaces_case")
        alt = diverse(ranked.flatten(0, 1), group).view_as(raw)
        n = len(areas)
        photo = photo_scores(names, areas, owners, raw[:, :n], alt[:, :n])
        if photo["overall"]["plain"]["right"] != 117:
            raise ValueError("Unexpected control")
        counts = {}
        for split, examples in qs.items():
            for bridge in (False, True):
                idx = [i for i,q in enumerate(examples) if (q["intermediate"] != q["answer"]) == bridge]
                if not idx:
                    continue
                pos = [n+i for i in idx]
                key = split + ("_intermediate" if bridge else "_direct")
                stats = text_scores([examples[i] for i in idx], raw[:, pos], alt[:, pos], tok)
                stats["changed"] = int((raw[:, pos] != alt[:, pos]).any(2).sum())
                counts[key] = stats
            n += len(examples)
        report[variant] = dict(photo=photo, text=counts)
        print(variant, photo["overall"], counts)
    out = HERE / "data/diversity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

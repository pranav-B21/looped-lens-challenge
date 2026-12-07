"""Step 1b of the J-lens work: why are visits 37-42 blind? Read the state each layer actually reads.

    .venv/bin/python research/mixed_state_eval.py [--J research/data/jlens/J-P24-T64.pt] [--out FILE]

Inkling's residual stream restarts at every 6-layer block boundary (layers 0, 6, 12, 18). The
`hidden_states` a layer receives, which our saved states and every lens so far read, is only the
**partial sum of the current block**. Each layer then reads a mix, `attention_input(block_states,
hidden_states)`: a softmax over the RMS-normalised finished blocks and the partial, weighted by a
learned query of that layer. The model's final readout is the same kind of mix (`final_input`,
with its own query). In pass 3:

    visits 30-35 (layers 6-11):   blocks [E, P],          partial of block 1
    visits 36-41 (layers 12-17):  blocks [E, P, B1],      partial of block 2  (36's partial is all of B1)
    visits 42-47 (layers 18-23):  blocks [E, P, B1, B2],  partial of the coda (42's partial is all of B2)

E is the token's normalised embedding, P the prelude's block (the input of visit 30), B1 the input
of visit 36, B2 the input of visit 42. All of these except E are in our saved states, so both
mixes can be rebuilt here without NDIF:

    M_v  the mix visit v's own layer reads (its attention-input query; the query row for layers
         with three), which is an activation inside visit v's layer;
    F_v  the mix the final readout would make of the same blocks (final_input's query): "what the
         model would say if it stopped here".

Both are scored with the logit lens, beside the logit lens (L) and J-lens (J) on the partial, and
v8's trained lens at 46 (T). Weights: the mixing queries and the embedding rows of the tokens at
the two read positions are fetched by HTTP range requests from the checkpoint (research/data/mix/).
"""

import argparse
import json
import struct
from pathlib import Path

import requests
import torch
from huggingface_hub import get_token, hf_hub_url
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from answer_lens import HERE, MODEL_ID, VOCAB, lenses, load_states, pass_rate, votes
from collect_states import question_end
from jlens_eval import j_index

WEIGHTS = HERE / "data" / "mix" / "mix_weights.safetensors"
EMBED_ROWS = HERE / "data" / "mix" / "embed_rows.safetensors"


def checkpoint():
    url = hf_hub_url(MODEL_ID, "model-00001-of-00001.safetensors")
    headers = {"Authorization": f"Bearer {get_token()}"} if get_token() else {}
    session = requests.Session()

    def get(a, b):
        r = session.get(url, headers={**headers, "Range": f"bytes={a}-{b - 1}"}, timeout=600, allow_redirects=True)
        r.raise_for_status()
        assert len(r.content) == b - a
        return r.content

    (n,) = struct.unpack("<Q", get(0, 8))
    return json.loads(get(8, 8 + n)), 8 + n, get


def tensor(header, base, get, name, rows=None):
    info = header[name]
    dtype = {"F32": torch.float32, "BF16": torch.bfloat16}[info["dtype"]]
    a, b = info["data_offsets"]
    if rows is None:
        return torch.frombuffer(bytearray(get(base + a, base + b)), dtype=dtype).reshape(info["shape"]).clone()
    width = info["shape"][1] * torch.finfo(dtype).bits // 8
    return torch.stack([torch.frombuffer(bytearray(get(base + a + r * width, base + a + (r + 1) * width)), dtype=dtype).clone() for r in rows])


def fetch_weights(token_ids):
    header, base, get = None, None, None
    if not WEIGHTS.exists():
        header, base, get = checkpoint()
        w = {f"attn.{i + 1}": tensor(header, base, get, f"model.llm.attn_res.attn_queries.{i}").reshape(-1, 2304)[0] for i in range(23)}
        w["final"] = tensor(header, base, get, "model.llm.attn_res.output_query")
        w["embed_norm"] = tensor(header, base, get, "model.llm.embed_norm.weight")
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        save_file(w, str(WEIGHTS))
    have = load_file(str(EMBED_ROWS)) if EMBED_ROWS.exists() else {}
    missing = sorted({int(t) for t in token_ids} - {int(k) for k in have})
    if missing:
        if header is None:
            header, base, get = checkpoint()
        print(f"fetching {len(missing)} embedding rows", flush=True)
        rows = tensor(header, base, get, "model.llm.embed.weight", missing)
        have.update({str(t): r for t, r in zip(missing, rows)})
        save_file(have, str(EMBED_ROWS))
    return load_file(str(WEIGHTS)), have


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def mix(query, blocks, partial):
    """attention_input / final_input: softmax(q . norm(s) / sqrt(d)) weighted sum of norm(s)."""
    s = rms(torch.stack(blocks + [partial], dim=-2))  # [N, k, hidden]
    w = torch.softmax((s @ query) / s.shape[-1] ** 0.5, dim=-1)  # [N, k]
    return (w[..., None] * s).sum(-2), w


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--J", type=Path, default=HERE / "data" / "jlens" / "J-P24-T64.pt")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    head = load_file(str(HERE / "data" / "unembed.safetensors"))
    unembed, gain = head["unembed"][:VOCAB].float().to(device), head["norm"].float().to(device)
    junk = torch.tensor(lenses.junk_ids(tokenizer, VOCAB))
    J = torch.load(args.J)["J"] if args.J.exists() else None
    v8 = {k.split(".")[-1]: v.float().to(device) for k, v in load_file(str(HERE / "data" / "publish" / "answer_lens_v3.safetensors")).items()}

    def jsonl(path):
        return {q["id"]: q for q in map(json.loads, open(path))}

    held_q = jsonl(HERE / "data" / "broad" / "heldout.jsonl")
    dev_q = jsonl(HERE / "data" / "dev" / "questions.jsonl")
    held_rows, visits = load_states(HERE / "data" / "states" / "heldout", held_q)
    dev_rows, _ = load_states(HERE / "data" / "states" / "dev", dev_q)
    assert visits == list(range(30, 48))
    splits = {
        "held-out": (held_rows, held_q),
        "dev chat": ([r for r in dev_rows if dev_q[r["id"]]["style"] == "chat"], dev_q),
        "dev plain": ([r for r in dev_rows if dev_q[r["id"]]["style"] == "plain"], dev_q),
    }

    # The token ids at the two saved positions (as research/collect_states.py chose them).
    pos_tokens = {}
    for rows, qs in splits.values():
        for r in rows:
            q = qs[r["id"]]
            ids = tokenizer(q["model_input"], add_special_tokens=False)["input_ids"]
            pos_tokens[r["id"]] = (ids[q["read_position"]], ids[question_end(tokenizer, ids, q["read_position"])])
    w, embed_rows = fetch_weights([t for pair in pos_tokens.values() for t in pair])
    w = {k: v.float().to(device) for k, v in w.items()}

    def logits_of(s):
        s = rms(s) * gain
        return (s @ unembed.T).cpu().index_fill(1, junk, float("-inf"))

    cache, tables, golds, fams, weights_seen = {}, {}, {}, {}, {}
    for split, (rows, qs) in splits.items():
        ids = [r["id"] for r in rows]
        golds[split] = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in ids])
        fams[split] = [qs[i]["family"] for i in ids]
        for pname, pos in (("read", 0), ("q", 1)):
            X = torch.stack([r["x"][:, pos] for r in rows]).float().to(device)  # [N, 18, hidden]
            E = torch.stack([embed_rows[str(pos_tokens[i][pos])] for i in ids]).float().to(device)
            E = rms(E) * w["embed_norm"]  # the model's normalised embedding (Inkling2LoopNormedEmbedding)
            P, B1, B2 = X[:, 0], X[:, 6], X[:, 12]
            table = {}
            with torch.no_grad():
                for k, visit in enumerate(visits):
                    h = X[:, k]
                    layer = visit - 24 if visit < 42 else visit - 24  # pass 3: visit 30 -> layer 6; coda: 42 -> 18
                    blocks = [E, P] if visit < 36 else ([E, P, B1] if visit < 42 else [E, P, B1, B2])
                    if visit in (30, 36, 42):  # at a block boundary the partial is the finished block
                        blocks = blocks[:-1]
                    M, wm = mix(w[f"attn.{layer}"], blocks, h)
                    F, wf = mix(w["final"], blocks, h)
                    weights_seen[(split, pname, visit)] = (wm.mean(0).tolist(), wf.mean(0).tolist())
                    table[(visit, "L")] = votes(logits_of(h).topk(10).indices, qs, ids, tokenizer, cache)
                    table[(visit, "M")] = votes(logits_of(M).topk(10).indices, qs, ids, tokenizer, cache)
                    table[(visit, "F")] = votes(logits_of(F).topk(10).indices, qs, ids, tokenizer, cache)
                    if J is not None:
                        Jv = J[j_index(visit)].float().to(device)
                        table[(visit, "J")] = votes(logits_of(h @ Jv.T).topk(10).indices, qs, ids, tokenizer, cache)
                    if visit == 46:
                        t = h + (h @ v8["U"]) @ v8["V"].T + v8["b"]
                        table[(46, "T")] = votes(logits_of(t).topk(10).indices, qs, ids, tokenizer, cache)
            tables[(pname, split)] = table
        print(f"{split}: {len(rows)} questions", flush=True)

    lens_names = ["L", "J", "M", "F"] if J is not None else ["L", "M", "F"]

    def score(pname, design):
        return {s: pass_rate(tables[(pname, s)], design, golds[s], fams[s]) for s in splits}

    results = {}
    for pname in ("read", "q"):
        print(f"\nposition {pname}: one readout alone, held-out / dev chat / dev plain; mix weights (layer's own; final's) on held-out")
        print(f"{'visit':>5}  " + "  ".join(f"{n:>16}" for n in lens_names) + "   weights M | F (blocks..., partial)")
        for visit in visits:
            r = {n: score(pname, [(visit, n)]) for n in lens_names}
            results[f"{pname} {visit} alone"] = {n: {s: r[n][s][0] for s in splits} for n in r}
            wm, wf = weights_seen[("held-out", pname, visit)]
            print(f"{visit:>5}  " + "  ".join(" / ".join(f"{r[n][s][0]:.2f}" for s in splits).rjust(16) for n in lens_names)
                  + "   " + " ".join(f"{x:.2f}" for x in wm) + " | " + " ".join(f"{x:.2f}" for x in wf), flush=True)

    late = [36, 43, 44, 45, 46, 47]
    designs = {
        "v8 (L 36,43-45,47 + T46)": [(v, "T" if v == 46 else "L") for v in late],
        "F 36,43-47": [(v, "F") for v in late],
        "M 36,43-47": [(v, "M") for v in late],
        "F 34,36,38-40 (leaders' visits)": [(v, "F") for v in (34, 36, 38, 39, 40)],
        "M 34,36,38-40 (leaders' visits)": [(v, "M") for v in (34, 36, 38, 39, 40)],
        "F 38-47": [(v, "F") for v in range(38, 48)],
        "F 37-41 + v8's late": [(v, "F") for v in (37, 38, 39, 40, 41)] + [(v, "T" if v == 46 else "L") for v in late if v != 36] ,
    }
    print(f"\n{'design':<34} {'pos':<4} " + " ".join(f"{s:>9}" for s in splits) + f" {'mean':>6}")
    for label, d in designs.items():
        for pname in ("read", "q"):
            r = score(pname, d)
            mean = sum(r[s][0] for s in splits) / len(splits)
            results[f"{pname} {label}"] = {s: r[s][0] for s in splits}
            print(f"{label:<34} {pname:<4} " + " ".join(f"{r[s][0]:9.3f}" for s in splits) + f" {mean:6.3f}", flush=True)

    # Greedy, one lens per visit, at most 10 visits, on the mean of held-out and dev chat. Optimistic.
    for pname in ("read", "q"):
        chosen, best = [], -1.0
        while len(chosen) < 10:
            options = [(v, n) for v in visits for n in lens_names + (["T"] if v == 46 else []) if v not in {c[0] for c in chosen}]
            value, o = max(((lambda r: (r["held-out"][0] + r["dev chat"][0]) / 2)(score(pname, chosen + [o])), o) for o in options)
            if value <= best:
                break
            best = value
            chosen.append(o)
        r = score(pname, chosen)
        results[f"{pname} greedy"] = {"design": chosen, **{s: r[s][0] for s in splits}}
        print(f"greedy at {pname}: {chosen} -> " + " / ".join(f"{r[s][0]:.3f}" for s in splits), flush=True)

    if args.out:
        args.out.write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()

"""Fit our own direct reader on the states of our own prompts. Offline, on this Mac.

    reader_fit.py --inner "name:rank=64,decay=0.1" ...    # choose settings: some training kinds left out
    reader_fit.py --final "rank=64,decay=0.1" --out FILE  # fit on every training kind and save; reader_eval.py reads it
    reader_fit.py --sets reader,reader2 --final ...       # both rounds of prompts; round one's held-out kinds then train

A reader adds to the normed state a low-rank correction of [h, stored blocks], and decodes with the model's own
unembedding. It starts as the plain lens (the correction is zero). The held-out kinds never choose anything: settings
are chosen by leaving training kinds out (FOLDS).
"""
import argparse
from collections import defaultdict
import json
import random
import time

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from kinds_collect import blocks_at
from kinds_score import OURS, Head, unit
from reader_collect import STORE, VISITS
from score import norm
from wsb_split import held_out

FOLDS = (("two-step", "two-step, plain", "story", "topic", "user: job"),
         ("chain", "keep several in mind", "foreign: meaning", "foreign: word", "user: origin"))
BASE = dict(rank=64, decay=0.1, epochs=3, lr=1e-3, blocks=1, cap=6000, pull=0.0, right=0, drop=0.0)
OPTIONS = 12  # word forms compared per question


class Data:
    def __init__(self, dev, sets=("reader",)):
        self.dev, self.head = dev, Head(dev)
        books = {s: [json.loads(line) for line in open(STORE.parent / s / ("panel.jsonl" if s == "wsb" else "questions.jsonl"))] for s in sets}
        for r in books.get("wsb", []):  # the benchmark's panel: a fixed quarter is never trained on
            r |= dict(kind="bench: " + r["kind"], split="bench" if held_out(r["id"]) else "train", also=[], answer=[])
        if "reader2" in books:  # round one's held-out kinds have been read: train on them, but not on a group round two keeps for dev
            kept = {(r["kind"], r["gold"][0]) for r in books["reader2"] if r["split"] == "dev" and r["kind"] in ("category", "scene")}
            for r in books.get("reader", []):
                if r["split"] == "heldout":
                    r["split"] = "dev" if (r["kind"], r["gold"][0]) in kept else "train"
        self.rows = {r["id"]: r for rows in books.values() for r in rows}
        parts = [torch.load(f, weights_only=False) for s in sets for f in sorted((STORE.parent / s / "states").glob("*.pt"))]
        self.x, self.first = (torch.cat([p[k] for p in parts]) for k in ("x", "first"))
        self.cells = [tuple(c) for p in parts for c in p["cells"]]
        tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
        n = len(self.head.w)
        ids = {}
        self.word = torch.tensor([ids.setdefault(norm(t), len(ids)) for t in tok.batch_decode([[i] for i in range(n)])])
        self.word[self.head.junk.cpu()] = -1
        forms = defaultdict(list)
        for i, w in enumerate(self.word.tolist()):
            forms[w].append(i)
        self.tokens = lambda words: [t for w in {norm(w) for w in words} if w in ids and ids[w] in forms for t in forms[ids[w]]]
        nexts = {q: t for p in parts if "next" in p for q, t in zip(p["prompts"], p["next"][:, 0].tolist())}
        self.kind = [self.rows[q]["kind"] for q, _ in self.cells]
        self.split = [self.rows[q]["split"] for q, _ in self.cells]
        self.right = []
        self.names, self.which = torch.full((len(self.cells), OPTIONS), -2), torch.zeros(len(self.cells), OPTIONS, dtype=torch.long)
        for i, (q, _) in enumerate(self.cells):
            r = self.rows[q]
            opened = {norm(a)[:3] if norm(a).isdigit() else norm(a) for a in r["answer"]}
            self.right.append(not opened or norm(tok.decode([nexts[q]])) in opened)
            seen = {}
            for o, options in enumerate([r["gold"], *r["wrong"]]):
                for f in options:
                    if norm(f) in ids:
                        seen.setdefault(ids[norm(f)], o)
            for j, (w, o) in enumerate(list(seen.items())[:OPTIONS]):
                self.names[i, j], self.which[i, j] = w, o

    def inputs(self, idx, visit, all_blocks=False):
        part = {u: self.x[idx, j].to(self.dev).float() for j, u in enumerate(VISITS)
                if u == visit or (u, visit) in {(24, 27), (24, 29), (36, 42)} or (visit > 42 and u in (36, 42))}
        return part[visit], blocks_at(part, self.first[idx].to(self.dev).float(), visit)[:, 0 if all_blocks else 1:]

    def vote(self, idx, top):
        """The option each line names: 0 is the gold, -1 is none."""
        hit = self.word[top][:, :, None] == self.names[idx][:, None]
        flat = hit.flatten(1)
        at = flat.long().argmax(1)
        return torch.where(flat.any(1), self.which[idx].gather(1, (at % OPTIONS)[:, None])[:, 0], -1)


def features(h, blocks, use_blocks):
    return torch.cat([unit(h)[:, None], unit(blocks)], 1).flatten(1) if use_blocks else unit(h)


def changed(h, p):
    """The state with a low-rank edit, in units of its own size."""
    size = (h.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    return h + size * (h / size @ p["down"] @ p["up"] + p["bias"])


def fit(data, visit, idx, s, seed=0, coda=None):
    """Low-rank correction for one visit, trained to rank the label above the rest of a candidate vocabulary.

    With ``coda`` (coda_local.Coda) the correction is an edit of the state, which then runs through the model's own last
    layers; the gradient comes back through them. Without it, the correction is added to the normed state.
    """
    dev, head = data.dev, data.head
    g = torch.Generator().manual_seed(seed)
    by = defaultdict(list)
    for i in idx:
        if not (s["right"] and data.kind[i] in ("sum", "sum, plain", "chain", "story") and not data.right[i]):
            by[data.kind[i]].append(i)
    rng, use = random.Random(seed), []
    for part in by.values():
        use += part if len(part) <= s["cap"] else rng.sample(part, int(s["cap"]))
    gold, also = {}, {}
    for i in list(use):
        r = data.rows[data.cells[i][0]]
        gold[i], also[i] = data.tokens(r["gold"]), data.tokens([f for o in r["also"] for f in o])
    use = torch.tensor([i for i in use if gold[i]])
    with torch.no_grad():
        some = use[torch.randperm(len(use), generator=g)[:4096]]
        rivals = torch.cat([head.top(head.normed(data.inputs(p, visit)[0])).cpu().flatten() for p in some.split(256)])
        if coda:  # the reply's next words, which the unedited state gives
            rivals = torch.cat([rivals, *(head.top(head.normed(coda(*data.inputs(p, visit, True), visit))).cpu().flatten() for p in some[:1024].split(256))])
    free = (~head.junk.cpu()).nonzero()[:, 0]
    near = torch.cat([torch.tensor(gold[i] + also[i]) for i in use.tolist()] + [rivals]).unique()
    pool = torch.cat([near, free[torch.randperm(len(free), generator=g)[:16000]]]).unique()
    place = torch.full((len(head.w),), -1)
    place[pool] = torch.arange(len(pool))
    w = head.w[pool.to(dev)]
    h, b = data.inputs(use[:1], visit)
    size = 2304 if coda else features(h, b, s["blocks"]).shape[1]
    rank = int(s["rank"])
    down = (torch.randn(size, rank, generator=g) / size ** 0.5).to(dev).requires_grad_()
    up = torch.zeros(rank, 2304, device=dev, requires_grad=True)
    bias = torch.zeros(2304, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([down, up, bias], lr=s["lr"], weight_decay=s["decay"])
    steps = int(s["epochs"] * (len(use) // 256))
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, s["lr"], total_steps=steps, pct_start=0.1)
    order = torch.cat([torch.randperm(len(use), generator=g)[:len(use) // 256 * 256] for _ in range(int(s["epochs"]) + 1)])
    for k in range(steps):
        now = use[order[k * 256:(k + 1) * 256]]
        h, b = data.inputs(now, visit, bool(coda))
        if coda:
            z = unit(h)
            shift = z @ down @ up + bias
            score = head.normed(coda(changed(h, dict(down=down, up=up, bias=bias)), b, visit)) @ w.T
        else:
            u = features(h, b, s["blocks"])
            if s["drop"]:
                u = torch.nn.functional.dropout(u, s["drop"])
            shift = u @ down @ up + bias
            z = head.normed(h)
            score = (z + shift) @ w.T
        a = [(r, t) for r, i in enumerate(now.tolist()) for t in gold[i]]
        c = [(r, t) for r, i in enumerate(now.tolist()) for t in also[i]]
        is_gold, is_also = (torch.zeros(score.shape, dtype=torch.bool) for _ in range(2))
        is_gold[[r for r, _ in a], place[[t for _, t in a]]] = True
        if c:
            is_also[[r for r, _ in c], place[[t for _, t in c]]] = True
        is_gold, is_also = is_gold.to(dev), is_also.to(dev)
        low = torch.finfo(score.dtype).min / 4
        rest = score.masked_fill(is_also, low)
        loss = (rest.logsumexp(1) - rest.masked_fill(~is_gold, low).logsumexp(1)).mean()
        if c:
            has = is_also.any(1).float()
            rest = score.masked_fill(is_gold, low)
            loss = loss + 0.4 * ((rest.logsumexp(1) - rest.masked_fill(~is_also, low).logsumexp(1)) * has).mean()
        if s["pull"]:
            loss = loss + s["pull"] * (shift.square().sum(1) / z.square().sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return {k: v.detach() for k, v in dict(down=down, up=up, bias=bias).items()}


@torch.no_grad()
def read(data, visit, idx, p):
    """Votes of one visit's lines, on the full vocabulary. p None is the plain lens."""
    out = []
    for part in idx.split(256):
        h, b = data.inputs(part, visit)
        z = data.head.normed(h)
        if p is not None:
            z = z + features(h, b, p["down"].shape[0] > 2304) @ p["down"] @ p["up"] + p["bias"]
        out.append(data.vote(part, data.head.top(z).cpu()))
    return torch.cat(out)


def passed(votes):
    count = torch.stack([(votes == k).sum(1) for k in range(OPTIONS)], 1)
    return count[:, 0] > count[:, 1:].max(1).values


def pick(data, want, cap=None, seed=0):
    """Cells to read, at most cap for each kind and place."""
    by = defaultdict(list)
    for i, (k, s) in enumerate(zip(data.kind, data.split)):
        if want(k, s):
            by[k, data.cells[i][1]].append(i)
    rng = random.Random(seed)
    return {k: v if not cap or len(v) <= cap else rng.sample(v, cap) for k, v in by.items()}


def settings(text):
    s = dict(BASE)
    for part in filter(None, text.split(",")):
        k, v = part.split("=")
        s[k] = type(BASE[k])(float(v))
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inner", nargs="*")
    parser.add_argument("--final")
    parser.add_argument("--out")
    parser.add_argument("--sets", default="reader")
    parser.add_argument("--votes", help="keep the --inner votes of each visit here")
    parser.add_argument("--visits", default=",".join(map(str, OURS)))
    parser.add_argument("--rows", type=int, default=16000, help="training positions per fold in --inner")
    args = parser.parse_args()
    dev, visits = "mps", [int(v) for v in args.visits.split(",")]
    t = time.time()
    data = Data(dev, args.sets.split(","))
    print("loaded", round(time.time() - t, 1), "s", flush=True)
    if args.inner is not None:
        plain, kept = {}, {}
        for name in args.inner:
            name, _, text = name.partition(":")
            s, t, table = settings(text), time.time(), {}
            for f, fold in enumerate(FOLDS):
                train = [i for i, (k, sp) in enumerate(zip(data.kind, data.split)) if sp == "train" and k not in fold]
                train = random.Random(0).sample(train, min(args.rows, len(train)))
                groups = {**pick(data, lambda k, sp: sp in ("train", "dev") and k in fold, 150), **pick(data, lambda k, sp: sp == "dev" and k not in fold, 60)}
                cells = torch.tensor([i for v in groups.values() for i in v])
                if f not in plain:
                    plain[f] = torch.stack([read(data, v, cells, None) for v in visits], 1)
                got = torch.stack([read(data, v, cells, fit(data, v, train, s)) for v in visits], 1)
                kept[name, f] = dict(groups={k: len(v) for k, v in groups.items()}, fold=fold, visits=visits, plain=plain[f], got=got)
                start = 0
                for (k, place), v in groups.items():
                    part = slice(start, start := start + len(v))
                    table[("new " if k in fold else "seen ") + k, place] = (len(v), *(q for m in (plain[f], got) for q in (
                        passed(m[part]).float().mean().item(), (m[part] == 0).float().mean().item(), (m[part] > 0).float().mean().item())))
            print(f"\n{name} {text} {time.time() - t:.0f} s   pass, gold lines, wrong lines: plain -> reader")
            for (k, place), r in table.items():
                if k.startswith("new"):
                    print(f"  {k:<28}{place:<17}{r[0]:>4}  {r[1]:.2f} -> {r[4]:.2f}   {r[2]:.2f} -> {r[5]:.2f}   {r[3]:.2f} -> {r[6]:.2f}")
            for g in ("new", "seen"):
                part = [r for (k, _), r in table.items() if k.startswith(g)]
                m = [sum(r[j] for r in part) / len(part) for j in range(1, 7)]
                print(f"  mean {g:<40}      {m[0]:.3f} -> {m[3]:.3f}   {m[1]:.3f} -> {m[4]:.3f}   {m[2]:.3f} -> {m[5]:.3f}", flush=True)
        if args.votes:
            torch.save(kept, args.votes)
    if args.final is not None:
        s = settings(args.final)
        train = [i for i, sp in enumerate(data.split) if sp == "train"]
        print(len(train), "training positions;", sorted({data.kind[i] for i in train}), flush=True)
        assert not {data.kind[i] for i in train} & {k for k, sp in zip(data.kind, data.split) if sp == "heldout"}
        weights = {}
        for v in visits:
            t = time.time()
            weights |= {f"{v}.{k}": x.cpu().contiguous() for k, x in fit(data, v, train, s).items()}
            print("visit", v, round(time.time() - t, 1), "s", flush=True)
        save_file(weights, args.out, {"settings": json.dumps(s), "visits": json.dumps(visits), "sets": args.sets})


if __name__ == "__main__":
    main()

"""Fit the second patch reader on every training picture, choose on validation, test once.

    v2_final.py --choose    compare penalties, rankings and training sets on validation pictures
    v2_final.py 24 36 ...   fit these visits, score the new test photos and graphics, save a part
    v2_final.py --join      join the parts into the weights file
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import sys

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save

import vg_fit
from patch_labels import NAMES, outline_words, outlines, shares
from vg_data import COLOURS, H, STORE, W, lab, P
from vg_fit import BLOCKS, merge
from v2_fit import rank
from wide import READ, picture, places

FLOOR, RANK, LAM, POWER = 6, 256, .1, .5
OLD = STORE.parent / "patch-reader-3b35c0b00ffa.safetensors"


def label(row):
    """Colour shares, lightness, exact words and box words for a row's 24 patches."""
    if row.get("old"):
        from vg_data import crop
        raw = (STORE / "photos" / f"{row['image']}.jpg").read_bytes()
        im, s, l, t = crop(raw)
        where, at = (s, s, l, t), row["patches"]
    else:
        im, where = picture(row)
        at = places(row, im)
    rgb, cols = np.asarray(im), im.width // P
    light = [float(lab(rgb[i // cols * P:i // cols * P + P, i % cols * P:i % cols * P + P])[..., 0].mean()) for i in at]
    if "seed" in row:
        return shares(rgb, at, cols), light, outline_words(where, at, cols), [set()] * 24
    sx, sy, l, t = where
    if l or t or not row.get("side"):
        w, h = Image.open(io.BytesIO((STORE / "photos" / f"{row['image']}.jpg").read_bytes())).size
        masks = outlines(row["coco"], (max(W, round(w * sx)), max(H, round(h * sy))), (l, t, l + W, t + H))
    else:
        masks = outlines(row["coco"], im.size)
    boxes = []
    for i in at:
        px, py = i % cols * P, i // cols * P
        boxes.append({n for n, x, y, w, h in row["objects"]
                      if max(0, min((x + w) * sx - l, px + P) - max(x * sx - l, px)) * max(0, min((y + h) * sy - t, py + P) - max(y * sy - t, py)) >= P * P / 2})
    return shares(rgb, at, cols), light, outline_words(masks, at, cols), boxes


# merge() cuts "buses" and "leaves" one letter short, and some box names are not things.
CUT = {"bu": "bus", "leave": "leaf"}
NOT_THINGS = {"the", "this", "he", "two", "left", "right", "part", "short", "down"}


def repair(e):
    index = {w: i for i, w in enumerate(e["words"])}
    for bad, good in CUT.items():
        if bad in index:
            for k in ("exact", "boxes"):
                e[k][..., index[good]] |= e[k][..., index[bad]]
    keep = [i for i, w in enumerate(e["words"]) if w not in CUT and w not in NOT_THINGS]
    return e | dict(words=[e["words"][i] for i in keep], exact=e["exact"][..., keep], boxes=e["boxes"][..., keep])


def data():
    """States [pictures, 24, 11, 2304] in READ order then blocks, and the matching labels."""
    old = [torch.load(f, weights_only=True) for f in sorted((STORE / "states").glob("*.pt"))]
    new = [torch.load(f, weights_only=True) for f in sorted((STORE / "wide").glob("*.pt"))]
    pick = [vg_fit.VISITS.index(v) for v in READ] + [10, 11, 12, 13]
    x = torch.cat([p["x"][:, :, pick] for p in old] + [p["x"] for p in new])
    names = [str(i) for p in old for i in p["images"]] + [i for p in new for i in p["images"]]
    path = STORE / "labels3.pt"
    if path.exists() and (e := torch.load(path, weights_only=True))["names"] == names:
        return x, repair(e)
    rows = {str(r["image"]): dict(r, old=True) for r in json.loads((STORE / "rows.json").read_text())}
    rows |= {str(r["image"]): r for r in json.loads((STORE / "wide.json").read_text())}
    rows = [rows[n] for n in names]
    with ProcessPoolExecutor(8) as ex:
        made = list(ex.map(label, rows, chunksize=100))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    single = lambda w: w.isalpha() and len(tok.encode(" " + w, add_special_tokens=False)) == 1
    train = [r["split"] == "train" for r in rows]
    per = [set().union(*o, *b) for _, _, o, b in made]
    to = merge(set().union(*per))
    # Exact words keep their own form (graphics say "dots", "letters"); box words go to the singular.
    count = Counter(w for p, t, m in zip(per, train, made) if t for w in {to[w] for w in p} | set().union(*m[2]))
    words = sorted(w for w, n in count.items() if n >= FLOOR and w not in COLOURS and w not in ("light", "dark") and single(w))
    index = {w: i for i, w in enumerate(words)}
    exact, boxes = (torch.zeros(len(rows), 24, len(words), dtype=torch.bool) for _ in range(2))
    for a, (_, _, o, b) in enumerate(made):
        for i in range(24):
            for w in o[i]:
                if (k := index.get(w, index.get(to[w]))) is not None:
                    exact[a, i, k] = True
            for w in b[i]:
                if (k := index.get(to[w])) is not None:
                    boxes[a, i, k] = True
    kind = ["graphic" if "seed" in r else "large" if r.get("side") else "crop" for r in rows]
    e = dict(names=names, words=words, exact=exact, boxes=boxes, train=torch.tensor(train), kind=kind,
             old=torch.tensor([bool(r.get("old")) for r in rows]),
             colours=torch.tensor(np.stack([m[0] for m in made])).float(), light=torch.tensor([m[1] for m in made]))
    torch.save(e, path)
    return x, repair(e)


def features(x, visit):
    """x: [n, 11, d]. The running state and this visit's stored blocks, each over its own RMS."""
    f = torch.cat([x[:, READ.index(visit)][:, None], x[:, 7:7 + BLOCKS.get(visit, 4)]], 1).float()
    return (f / (f.square().mean(-1, keepdim=True) + 1e-6).sqrt()).flatten(1) / f[0].numel() ** .5


def targets(e, i):
    y = e["exact"][i].float() + .5 * (e["boxes"][i] & ~e["exact"][i]).float()
    return torch.cat([e["colours"][i], e["light"][i][..., None] / 50 - 1, y], -1).flatten(0, 1)


class Ridge:
    """Ridge from sums over chunks, so all pictures never sit in memory as float32."""

    def __init__(self, x, e, ids, visit):
        self.n, chunks = 0, ids.split(400)
        for c in chunks:
            f, y = features(x[c].flatten(0, 1), visit), targets(e, c)
            if not self.n:
                self.g, self.c = torch.zeros(f.shape[1], f.shape[1]), torch.zeros(f.shape[1], y.shape[1])
                self.f, self.y = torch.zeros(f.shape[1]), torch.zeros(y.shape[1])
            self.g += f.T @ f
            self.c += f.T @ y
            self.f += f.sum(0)
            self.y += y.sum(0)
            self.n += len(f)
        self.f, self.y = self.f / self.n, self.y / self.n
        self.g -= self.n * torch.outer(self.f, self.f)
        self.c -= self.n * torch.outer(self.f, self.y)

    def solve(self, lam, rank_=None):
        a = self.g + lam * self.g.diagonal().mean() * torch.eye(len(self.g))
        w = torch.cholesky_solve(self.c, torch.linalg.cholesky(a))
        if rank_ is None:
            return w, self.y - self.f @ w
        v = torch.linalg.eigh(w.T @ self.g @ w)[1][:, -rank_:]
        return w @ v, v.T, self.y - self.f @ w


def lines(s, base, power):
    """Indices of 2 colours and 7 words for scores [n, 12 + words]."""
    return s[:, :11].topk(2).indices, rank(s[:, 12:], base[12:].clamp(1e-3, .999), power).topk(7).indices


def report(name, hue, obj, e, ids):
    c, o = e["colours"][ids].flatten(0, 1), e["exact"][ids].flatten(0, 1)
    has, top = o.any(1), c.argmax(1)
    vivid = torch.tensor([n not in ("gray", "black", "white") for n in NAMES])[top] & (c.max(1).values >= .5)
    ok = lambda i: o.gather(1, i.clamp_min(0)) & (i >= 0)
    swap = torch.arange(len(o)).roll(24 * 7)
    r = dict(colour1=c.gather(1, hue[:, :1]) >= .25, vivid=(hue[vivid] == top[vivid, None]).any(1), object=ok(obj)[has].any(1),
             any_label=(o | e["boxes"][ids].flatten(0, 1)).gather(1, obj.clamp_min(0)).logical_and(obj >= 0).any(1), first=ok(obj)[has][:, 0], right=ok(obj)[has].float().mean(1), swapped=ok(obj[swap])[has].any(1))
    print(f"{name:<30}" + " ".join(f"{k} {v.float().mean():.3f}" for k, v in r.items()), flush=True)


def old_lines(x, e, ids, visit):
    """The submitted reader's lines, its words matched to this vocabulary (-1 when absent)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    w = load_file(str(OLD))
    index = {t: i for i, t in enumerate(e["words"])}
    own = torch.tensor([index.get(tok.decode([t]).strip(), -1) for t in w["ids"][13:].tolist()])
    s = features(x[ids].flatten(0, 1), visit) @ w[f"{visit}.A"].float() @ w[f"{visit}.B"].float() + w[f"{visit}.bias"]
    return s[:, :11].topk(2).indices, own[s[:, 12:].topk(7).indices]


def main():
    if "--join" in sys.argv:
        out = {}
        for part in sorted(STORE.glob("part-*.pt")):
            out |= torch.load(part, weights_only=True)
        assert {f"{v}.A" for v in READ} <= set(out)
        for v in READ:  # fold the ranking correction into the map, so the lens only multiplies and adds
            base, scale = out.pop(f"{v}.base"), out.pop(f"{v}.scale")
            b, bias = out[f"{v}.B"].float(), out[f"{v}.bias"]
            b[:, 12:] *= scale
            bias[12:] = (bias[12:] - base) * scale
            out |= {f"{v}.B": b.half().contiguous(), f"{v}.bias": bias}
        raw = save(out)
        digest = hashlib.sha256(raw).hexdigest()
        path = STORE.parent / f"patch-reader-{digest[:12]}.safetensors"
        path.write_bytes(raw)
        return print(path.name, "bytes", len(raw), "sha256", digest)
    torch.set_num_threads(4)
    x, e = data()
    kind = np.array(e["kind"])
    train = e["train"].nonzero().flatten()
    print("pictures", len(x), Counter(e["kind"]), "words", len(e["words"]))
    if "--choose" in sys.argv:
        order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(0))]
        val, fit = order[:400], order[400:]
        photo, graphic = val[torch.tensor(kind[val] != "graphic")], val[torch.tensor(kind[val] == "graphic")]
        f = features(x[val].flatten(0, 1), 44)
        is_photo = torch.tensor(kind[val] != "graphic").repeat_interleave(24)
        for name, ids in (("all", fit), ("first 1,500 only", fit[e["old"][fit]]), ("no graphics", fit[torch.tensor(kind[fit] != "graphic")])):
            m = Ridge(x, e, ids, 44)
            for lam in (.3, 1., 3.) if name == "all" else (LAM,):
                w, b = m.solve(lam)
                s = f @ w + b
                for power in (0, .25, .5) if lam == LAM and name == "all" else (POWER,):
                    hue, obj = lines(s, m.y, power)
                    report(f"{name} lam {lam} pow {power} PHOTO", hue[is_photo], obj[is_photo], e, photo)
                    report(f"{'':<24}GRAPH", hue[~is_photo], obj[~is_photo], e, graphic)
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    ids = [tok.encode(" " + w, add_special_tokens=False) for w in [*COLOURS, "light", "dark", *e["words"]]]
    assert all(len(i) == 1 for i in ids) and len({i[0] for i in ids}) == len(ids)
    out = {"ids": torch.tensor(ids).flatten()}
    test = (~e["train"] & ~e["old"]).nonzero().flatten()
    sets = [("photos", test[torch.tensor(kind[test] != "graphic")]), ("graphics", test[torch.tensor(kind[test] == "graphic")])]
    visits = [int(v) for v in sys.argv[1:]]
    for v in visits:
        m = Ridge(x, e, train, v)
        a, b, bias = m.solve(LAM, RANK)
        a, b = a.half(), b.half()
        base = m.y[12:].clamp(1e-3, .999)
        # The ranking correction is a fixed shift and scale per word, so it is stored ready to use.
        scale = (base * (1 - base)).sqrt() ** -POWER
        out |= {f"{v}.A": a.contiguous(), f"{v}.B": b.contiguous(), f"{v}.bias": bias.contiguous(),
                f"{v}.base": base.contiguous(), f"{v}.scale": scale.contiguous()}
        for name, t in sets:
            s = features(x[t].flatten(0, 1), v) @ a.float() @ b.float() + bias
            report(f"{v} {name} new", *lines(s, m.y, POWER), e, t)
            if v in (24, 44):
                flat = m.y.expand(len(s), -1)
                report(f"{v} {name} one fixed line", flat[:, :11].topk(2).indices, flat[:, 12:].topk(7).indices, e, t)
                report(f"{v} {name} submitted", *old_lines(x, e, t, v), e, t)
    torch.save(out, STORE / f"part-{visits[0]}.pt")


if __name__ == "__main__":
    main()

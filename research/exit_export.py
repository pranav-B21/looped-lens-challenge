"""Pack the text reader and the image maps for visits 12 and 42 into the file the entry fetches, and check the lens on it.

    exit_export.py pack MIX.safetensors PATCH_EXTRA.pt     # writes research/data/text-reader-DIGEST.safetensors
    exit_export.py check FILE PATCH_FILE                   # submission/lenses.py against the fitting code, on this Mac
"""
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save

from exit_final import MIX

STORE = Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))


def pack(mix, extra):
    w, extra = load_file(mix), torch.load(extra, weights_only=False)
    out = {f"text.{v}.{k}": w[f"{v}.{r}.{k}"].contiguous() for v, r in MIX.items() for k in ("down", "up", "bias")}
    for v in (12, 42):  # as v2_final.py --join: the ranking correction is folded into the map
        a, b, bias, base = (extra["maps"][f"{v}.{k}"] for k in ("A", "B", "bias", "base"))
        base = base[12:].clamp(1e-3, .999)
        scale = (base * (1 - base)).sqrt() ** -.5
        b, bias = b.clone(), bias.clone()
        b[:, 12:] *= scale
        bias[12:] = (bias[12:] - base) * scale
        out |= {f"{v}.A": a.half().contiguous(), f"{v}.B": b.half().contiguous(), f"{v}.bias": bias.contiguous()}
    raw = save(out, {"routes": json.dumps(MIX), "trained_on": "own prompts, 813 WorkspaceBench prompts; image maps: Visual Genome photos and drawn graphics"})
    digest = hashlib.sha256(raw).hexdigest()
    path = STORE / f"text-reader-{digest[:12]}.safetensors"
    path.write_bytes(raw)
    print(path, len(raw), "bytes, sha256", digest)


class Local:
    """The parts of the model a lens may call, from the local copy of the last layers."""

    def __init__(self, coda, head):
        self.model = self.language_model = self
        self.layers, self.final_input = coda.layers, coda.mix
        self.norm = lambda h: head.normed(h.float()).to(h.dtype)
        self.lm_head = lambda h: h.float() @ head.w.T


@torch.no_grad()
def check(file, patch_file, n=160):
    import lenses
    from coda_local import Coda
    from exit_fit import tops
    from reader_fit import Data
    data, coda = Data("mps", ("wsb", "reader2")), Coda()
    model, packed, patch = Local(coda, data.head), load_file(file), load_file(patch_file)
    lenses.fetch = lambda repository, name, digest: packed if name == lenses.TEXT_CHECKPOINT else patch
    assert lenses.TEXT_CHECKPOINT == Path(file).name and lenses.TEXT_DIGEST == hashlib.sha256(Path(file).read_bytes()).hexdigest()
    pick = torch.tensor([i for i, s in enumerate(data.split) if s in ("bench", "heldout")])
    pick = pick[torch.randperm(len(pick), generator=torch.Generator().manual_seed(0))[:n]]
    for v, r in MIX.items():
        p = {k: packed[f"text.{v}.{k}"].to("mps") for k in ("down", "up", "bias")}
        want = tops(data, v, pick, p, coda if r == "exit" else None)
        h, b = data.inputs(pick, v, True)
        got = torch.stack([lenses.reader(model, x.to(torch.bfloat16), y.to(torch.bfloat16), v).cpu() for x, y in zip(h, b)])
        same = torch.stack([torch.isin(a, c).float().mean() for a, c in zip(got, want)]).mean()
        vote = (data.vote(pick, got) == data.vote(pick, want)).float().mean()
        print(f"visit {v} {r}: first word same {(got[:, 0] == want[:, 0]).float().mean():.3f}, ten shared {same:.3f}, vote same {vote:.3f}", flush=True)


if __name__ == "__main__":
    dict(pack=pack, check=check)[sys.argv[1]](*sys.argv[2:])

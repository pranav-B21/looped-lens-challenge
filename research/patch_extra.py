"""Fit the image reader's maps for visits 12 and 42 on the pictures v2_final.py used. Offline.

    patch_extra.py DATA OUT      # DATA: the patch-reader worktree's research/data/vg, only read

The text reader reads two visits the image reader had no maps for. Same pictures, labels, penalty, rank and ranking as
v2_final.py. At 42 the running state is the last stored block of the later visits, so it was saved for every picture. At 12 it
was not saved: that map reads the two stored blocks alone.
"""
from pathlib import Path
import sys

import numpy as np
import torch

import v2_final as v2
import vg_data

ROWS = {12: (7, 8), 42: (10, 7, 8, 9)}  # places in v2_final.data()'s [READ states, four stored blocks]


def features(x, visit):
    f = x[:, list(ROWS[visit])].float()
    return (f / (f.square().mean(-1, keepdim=True) + 1e-6).sqrt()).flatten(1) / f[0].numel() ** .5


def main():
    data, out = Path(sys.argv[1]), {}
    assert (data / "labels3.pt").exists()
    v2.STORE = vg_data.STORE = data
    torch.set_num_threads(6)
    x, e = v2.data()
    kind, train = np.array(e["kind"]), e["train"].nonzero().flatten()
    test = (~e["train"] & ~e["old"]).nonzero().flatten()
    sets = [("photos", test[torch.tensor(kind[test] != "graphic")]), ("graphics", test[torch.tensor(kind[test] == "graphic")])]
    known = v2.features
    for v in (12, 42, 44):  # 44 again, to compare with the published map's numbers
        v2.features = features if v in ROWS else known
        m = v2.Ridge(x, e, train, v)
        a, b, bias = m.solve(v2.LAM, v2.RANK)
        for name, ids in sets:
            s = v2.features(x[ids].flatten(0, 1), v) @ a + 0
            v2.report(f"visit {v} {name}", *v2.lines(s @ b + bias, m.y, v2.POWER), e, ids)
        if v in ROWS:
            out |= {f"{v}.A": a, f"{v}.B": b, f"{v}.bias": bias, f"{v}.base": m.y}
    torch.save(dict(maps=out, words=e["words"]), sys.argv[2])


if __name__ == "__main__":
    main()

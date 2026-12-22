"""Penalty and rank on validation pictures, for one visit (argument)."""
import sys

import numpy as np
import torch

from v2_final import Ridge, data, features, lines, report

if __name__ == "__main__":
    torch.set_num_threads(4)
    v = int(sys.argv[1])
    x, e = data()
    kind = np.array(e["kind"])
    train = e["train"].nonzero().flatten()
    order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(0))]
    val, fit = order[:400], order[400:]
    g = torch.tensor(kind[val] == "graphic")
    m, f, gg = Ridge(x, e, fit, v), features(x[val].flatten(0, 1), v), g.repeat_interleave(24)
    for lam, r in ((1., None), (.3, None), (.1, None), (.03, None), (.01, None), (.1, 256), (.1, 384)):
        *w, b = m.solve(lam, r)
        s = f @ (w[0] if r is None else w[0] @ w[1]) + b
        hue, obj = lines(s, m.y, .5)
        report(f"{v} lam {lam} rank {r} PHOTO", hue[~gg], obj[~gg], e, val[~g])
        report(f"{v} lam {lam} rank {r} GRAPH", hue[gg], obj[gg], e, val[g])

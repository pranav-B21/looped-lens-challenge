"""Compare the real v3 entry against the Round 6 reference with a local file fetch."""
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "r6-accuracy/research"))
from r6_confirm import collect_panel, questions, select, VISITS, JOINT
from r6_blocks import features, edit
from r6_accuracy import DATA
from runner.lens import load_entry

# The research code imports the plain control under "lenses".
spec = importlib.util.spec_from_file_location("candidate_v3", ROOT / "submission/lenses.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    function, visits = load_entry(ROOT / "submission/submission.yaml")
    if tuple(visits) != VISITS or function != "lenses.shared_lens":
        raise ValueError("Unexpected manifest")
    path = ROOT / "research/data" / entry.CHECKPOINT
    params = load_file(str(path))
    _, rows, _ = select()
    states, _ = collect_panel(rows, questions())
    expected = {}
    changes = {}
    entry._weights = None
    with patch("urllib.request.urlopen", return_value=io.BytesIO(path.read_bytes())) as fetch:
        with patch.object(entry, "logit_lens", lambda model, h, blocks, v: h):
            for v in visits:
                x = states[v]
                h = x[:, 0]
                if v in JOINT:
                    fit = tuple(params[f"{v}.{k}"] for k in ("A", "bias", "threshold"))
                    y = torch.stack([edit(a, b, fit, params["B"])
                                     for a, b in zip(h, features(x, True), strict=True)])
                else:
                    y = h
                actual = torch.stack([entry.shared_lens(None, a[0], a[1:], v) for a in x])
                if not torch.equal(actual, y):
                    raise ValueError(f"Mismatch at visit {v}")
                expected[v] = y
                changes[v] = (y != h).any(1).nonzero().flatten().tolist()
        weights = load_file(str(DATA / "unembed.safetensors"))
        def norm(x):
            x = x.float()
            return (x * (x.square().mean() + 1e-6).rsqrt() * weights["norm"].float()).bfloat16()
        def head(x):
            return (weights["unembed"] @ x.to(weights["unembed"].dtype)).float()
        model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(norm=norm)), lm_head=head)
        checks = 0
        for idx in [changes[v][0] for v in JOINT] + [len(states[24])-1]:
            for v in visits:
                x = states[v][idx]
                ids = entry.shared_lens(model, x[0], x[1:], v)
                target = entry._top(head(norm(expected[v][idx])))
                if ids.shape != (10,) or not torch.equal(target, ids) or ids.max() >= entry.VOCABULARY:
                    raise ValueError("Token contract failed")
                checks += 1
        if fetch.call_count != 1:
            raise ValueError("Checkpoint must load once per request")
    result = dict(positions=len(states[24]), visits=visits, changes={v:len(l) for v,l in changes.items()},
                  checks=checks, fetches=fetch.call_count)
    (ROOT / "research/data/candidate-check.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()

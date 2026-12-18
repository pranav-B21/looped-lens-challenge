"""Offline v2 equivalence check against the Round 5 reference at every visit."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from safetensors.torch import load_file
import torch

ROOT = Path(__file__).resolve().parents[1]
TREES = ROOT.parent
sys.path.insert(0, str(ROOT / "submission"))
import lenses
sys.path.insert(0, str(ROOT))
from runner.lens import load_entry
sys.path.insert(0, str(TREES / "r5-validation/research"))
from r5_eval import checkpoint, panel, project, VISITS
from r4_audit import candidate


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    function, visits = load_entry(ROOT / "submission/submission.yaml")
    if tuple(visits) != VISITS or function != "lenses.shared_lens":
        raise ValueError("Unexpected manifest")
    paths = {24: TREES / "r4-refit/research/data/r4-five-24.safetensors",
             46: TREES / "candidate-v1/research/data/photo-reader-v1.safetensors"}
    blobs = {lenses.CHECKPOINTS[v][0]: path.read_bytes() for v, path in paths.items()}
    params = checkpoint()
    v1 = candidate()
    _, _, _, states, _ = panel()
    expected = {}
    changed = {}
    lenses._weights.clear()
    def respond(url, timeout):
        return io.BytesIO(blobs[url.rsplit("/", 1)[1]])
    with patch("urllib.request.urlopen", side_effect=respond) as get:
        with patch.object(lenses, "logit_lens", lambda model, h, blocks, v: h):
            for i, v in enumerate(visits):
                x = states[:, i]
                if v == 24:
                    y = torch.stack([project(h, params) for h in x])
                elif v == 46:
                    y = torch.stack([v1(h) for h in x])
                else:
                    y = x
                actual = torch.stack([lenses.shared_lens(None, h.clone(), None, v) for h in x])
                if not torch.equal(actual, y):
                    raise ValueError(f"State mismatch at {v}")
                expected[v] = y
                changed[v] = (y != x).any(1).nonzero().flatten().tolist()

        weights = load_file(str(TREES.parent / "research/data/unembed.safetensors"))
        def norm(x):
            x = x.float()
            return (x * (x.square().mean() + 1e-6).rsqrt() * weights["norm"].float()).bfloat16()
        def head(x):
            return (weights["unembed"] @ x.to(weights["unembed"].dtype)).float()
        model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(norm=norm)), lm_head=head)
        checks = 0
        for idx in [changed[24][0], changed[46][0], len(states)-1]:
            for i, v in enumerate(visits):
                result = lenses.shared_lens(model, states[idx, i], None, v)
                target = lenses._top(head(norm(expected[v][idx])))
                if result.shape != (10,) or not torch.equal(result, target) or result.max() >= lenses.VOCABULARY:
                    raise ValueError("Token contract failed")
                checks += 1
        if get.call_count != 2:
            raise ValueError("Expected one download per checkpoint")
    result = dict(positions=len(states), visits=visits, changes={v:len(l) for v,l in changed.items()},
                  checks=checks, fetches=get.call_count)
    out = ROOT / "research/data/candidate-check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()

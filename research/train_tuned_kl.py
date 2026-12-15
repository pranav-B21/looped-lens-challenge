"""Fit a tuned lens the standard way: per visit, a correction trained so the lens's token
distribution matches the model's own final one (KL divergence), on generic text.

    .venv/bin/python research/train_tuned_kl.py --visits 34 36 44 45 46 [--rank 64] [--steps 600]

Inputs come from research/collect_acts.py: ``x``, the state entering each visit, and ``y``, the
final norm's input, at random positions of Wikitext and chat-wrapped Alpaca. No question, option
or answer is used. The lens is

    logits = unembed @ (rms(s) * gain),   s = rms(x) + (rms(x) @ A) @ B + b

with B and b starting at zero, so before training it is exactly the plain logit lens. The loss is
KL(final || lens) over the whole vocabulary. A tenth of the positions is held out; the step with
the lowest held-out KL is kept. Saved for research/tuned_eval.py as ``v{visit}.weight`` = I + A B
and ``v{visit}.bias``, and as the small ``v{visit}.A``, ``.B`` an entry would download.
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

DATA = Path("/Users/pranavbelligundu/Documents/GitHub/looped-lens-challenge/research/data")
VOCAB = 200_058


def rms(t):
    return t / t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--acts", type=Path, default=DATA / "acts-p2")
    parser.add_argument("--out", type=Path, default=DATA / "tuned_kl.safetensors")
    parser.add_argument("--visits", type=int, nargs="+", required=True)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-bias", action="store_true", help="no bias term: only a correction that depends on the state")
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    batches = [torch.load(p) for p in sorted(args.acts.glob("batch-*.pt"))]
    visits = batches[0]["visits"]
    x_all = rms(torch.cat([b["x"] for b in batches], dim=1).float())
    y = rms(torch.cat([b["y"] for b in batches], dim=0).float())
    n = y.shape[0]
    order = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    held, fit = order[: n // 10], order[n // 10 :]
    w = load_file(str(DATA / "unembed.safetensors"))
    unembed = w["unembed"][:VOCAB].to(device, torch.float16)
    gain = w["norm"].float().to(device)

    def logits(s):
        return (rms(s) * gain).half() @ unembed.T

    def kl(s, t):  # mean KL(final || lens) per position
        logq = torch.log_softmax(logits(s).float(), -1)
        logp = torch.log_softmax(logits(t).float(), -1)
        return (logp.exp() * (logp - logq)).sum(-1).mean()

    print(f"{n} positions ({len(fit)} fit, {len(held)} held out) on {device}")
    out = {}
    for visit in args.visits:
        x = x_all[visits.index(visit)]
        A = (torch.randn(2304, args.rank) / 2304**0.5).to(device).requires_grad_()
        B = torch.zeros(args.rank, 2304, device=device, requires_grad=True)
        b = torch.zeros(2304, device=device, requires_grad=True)
        opt = torch.optim.Adam([A, B] if args.no_bias else [A, B, b], lr=args.lr)
        xh, yh = x[held].to(device), y[held].to(device)

        def held_kl():
            with torch.no_grad():
                return sum(kl(xh[i:i + 128] + (xh[i:i + 128] @ A) @ B + b, yh[i:i + 128]).item() * len(xh[i:i + 128])
                           for i in range(0, len(xh), 128)) / len(xh)

        plain = held_kl()
        best = (plain, 0, A.detach().clone(), B.detach().clone(), b.detach().clone())
        gen = torch.Generator().manual_seed(visit)
        for step in range(1, args.steps + 1):
            idx = fit[torch.randint(len(fit), (args.batch,), generator=gen)]
            xb, yb = x[idx].to(device), y[idx].to(device)
            loss = kl(xb + (xb @ A) @ B + b, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 50 == 0:
                h = held_kl()
                if h < best[0]:
                    best = (h, step, A.detach().clone(), B.detach().clone(), b.detach().clone())
        h, step, A_, B_, b_ = best
        print(f"  visit {visit:>2}: held-out KL {h:.3f} (plain {plain:.3f}), kept step {step}", flush=True)
        out[f"v{visit}.A"], out[f"v{visit}.B"], out[f"v{visit}.bias"] = A_.cpu(), B_.cpu(), b_.cpu()
        out[f"v{visit}.weight"] = (torch.eye(2304) + A_.cpu() @ B_.cpu()).contiguous()
    save_file({k: v.float().contiguous() for k, v in out.items()}, str(args.out))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

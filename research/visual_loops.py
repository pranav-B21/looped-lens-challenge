"""Read each state separately and compare matched inputs offline."""
import torch
from visual_eval import TEST, VISITS, Head, load_cases, metrics, report, select, states


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()


def main():
    head, rows = Head(), load_cases()
    test = select(rows, TEST)
    prompt = select(rows, ("prefix",))
    neutral = select(rows, ("vertical",))[:len(prompt)]
    assert [r["intermediate"] for r in prompt] == [r["intermediate"] for r in neutral]
    result = {}
    for visit in VISITS:
        x = states(test, visit)
        details = {}
        for j in range(x.size(1)):
            z = x[:, j]
            name = "h" if j == 0 else f"block{j-1}"
            words = head.decode(head.logits(z))
            details[name] = dict(**metrics(test, {visit:words}),
                                 rms=z.square().mean(-1).sqrt().mean().item(),
                                 prefix_cos=cosine(states(prompt, visit)[:, j], states(neutral, visit)[:, j]),
                                 swap_cos=cosine(z, z.view(-1, 2, 4, z.size(-1)).flip(1).reshape_as(z)))
        if visit in (24, 36):
            details["prev_loop_cos"] = cosine(x[:, 0], states(test, visit - 12)[:, 0])
        result[visit] = details
        print(visit, [s["passed"] for s in details.values() if isinstance(s, dict)], flush=True)
    report("loops", result)


if __name__ == "__main__":
    main()

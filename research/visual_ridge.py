"""Diagnostic only. Eight-way classification on synthetic tiles, including a permutation control."""
import torch
from probe_visits import variants
from visual_eval import Head, BASE, PALETTE, REFERENCE, TEST, VISITS, load_cases, report, select, states, unit


def features(x, source):
    z = unit(x)
    if source == "h":
        z = z[:, :1]
    elif source == "block0":
        z = z[:, 1:2]
    elif source != "joint":
        raise ValueError(source)
    return torch.nn.functional.normalize(z.flatten(1))


def ridge(x, y, test, penalty=.1):
    """Dual form keeps the solve small. The intercept is unpenalized."""
    center = x.mean(0)
    x = x - center
    gram = x @ x.T
    weights = torch.linalg.solve(gram + penalty * torch.eye(len(x)), y - y.mean(0))
    return (test - center) @ x.T @ weights + y.mean(0)


def labels(rows):
    return torch.tensor([list(PALETTE).index(r["intermediate"]) for r in rows])


def summary(predictions, test):
    ok = predictions == labels(test)
    return dict(correct=ok.sum().item(), n=len(ok), complete=ok.view(-1, 4).all(1).sum().item())


def main():
    rows = load_cases()
    train, test = select(rows, REFERENCE), select(rows, TEST)
    assert {r["image"] for r in train}.isdisjoint(r["image"] for r in test)
    y = torch.nn.functional.one_hot(labels(train), len(PALETTE)).float()
    shuffle = torch.randperm(len(train), generator=torch.Generator().manual_seed(17))
    results = {}
    head = Head()
    token_ids, owners = variants(head.tokenizer, list(PALETTE))
    # Compare the largest logit of any supported spelling, over the same eight labels.
    owners = torch.tensor(owners)
    projection = head.weight[token_ids].T

    def plain(z):
        h = (unit(z) * head.gain).bfloat16().float()
        return owners[(h @ projection).bfloat16().float().argmax(1)]

    for source in ("h", "block0", "joint"):
        scores, baseline, raw = {}, {}, {}
        for v in VISITS:
            x, z = (features(states(part, v), source) for part in (train, test))
            if source != "joint":
                raw[v] = plain(states(test, v)[:, int(source == "block0")])
            scores[v] = ridge(x, y, z).argmax(1)
            baseline[v] = ridge(x, y[shuffle], z).argmax(1)
        results[source] = {v:summary(pred, test) for v,pred in scores.items()}
        for name, predictions in (("votes", scores), ("shuffled", baseline), ("plain", raw)):
            if not predictions:
                continue
            votes = torch.nn.functional.one_hot(torch.stack([predictions[v] for v in BASE]), len(PALETTE)).sum(0)
            best, ids = votes.topk(2)
            pred = ids[:, 0].masked_fill(best[:, 0] == best[:, 1], -1)
            results[source][name] = summary(pred, test)
        print(source, results[source]["votes"], "plain", results[source].get("plain"), "shuffled", results[source]["shuffled"])
    report("ridge", results)


if __name__ == "__main__":
    main()

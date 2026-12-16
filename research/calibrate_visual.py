"""Token-wise z-scoring fitted on 16 reference images. Same transform on held-out text."""
import torch
from visual_eval import BASE, Head, REFERENCE, TEST, load_cases, metrics, report, select, states
from paired_lens import DATA, load_46
from score import read_jsonl


def fit(scores):
    return scores.mean(0), scores.std(0, correction=0).clamp_min(1e-4)


def main():
    head, rows = Head(), load_cases()
    reference, test = select(rows, REFERENCE), select(rows, TEST)
    text = read_jsonl(DATA / "proxy/questions/heldout/questions.jsonl")
    text_x = load_46("heldout", text)
    result = {}
    raw, calibrated = {}, {}
    for v in BASE:
        mu, sd = fit(head.logits(states(reference, v)[:, 0]))
        scores = head.logits(states(test, v)[:, 0])
        raw[v] = head.decode(scores)
        calibrated[v] = head.decode((scores - mu) / sd)
        result[v] = dict(raw=metrics(test, {v:raw[v]}), calibrated=metrics(test, {v:calibrated[v]}))
        if v == 46:
            logits = head.logits(text_x)
            result["text46"] = dict(raw=metrics(text, {46:head.decode(logits)}),
                                    calibrated=metrics(text, {46:head.decode((logits - mu) / sd)}))
    result["visual"] = dict(raw=metrics(test, raw), calibrated=metrics(test, calibrated))
    print(result["visual"], result["text46"])
    report("calibration", result)


if __name__ == "__main__":
    main()

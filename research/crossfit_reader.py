"""Set the activation threshold using only out-of-fold background predictions."""
import torch

from round3_eval import Head, compare, correction, solve, training, unit
from visual_eval import report


def folds(n):
    if n%16:
        raise ValueError("Expected complete photos")
    order = torch.randperm(n//16, generator=torch.Generator().manual_seed(520))
    return (order%6).repeat_interleave(16)


def calibrate(head,x,areas):
    # Every patch from a photo belongs to one fold. A held-out photo cannot
    # contribute to the weights used to estimate its background evidence.
    fold = folds(len(x))
    estimates = []
    for k in range(6):
        train = fold!=k
        test = (~train) & (areas.amax(1)==0)
        A,b,_ = solve(head,x[train],areas[train])
        evidence = (unit(x[test])/x.size(1)**.5)@A + b
        estimates.append(evidence.amax(1))
    maxima = torch.cat(estimates)
    return float(torch.quantile(maxima,.975)),len(maxima)


def main():
    head = Head()
    x,areas = training()
    threshold,n = calibrate(head,x,areas)
    print("Threshold",threshold,"from",n,"background tiles",flush=True)
    params = solve(head,x,areas)
    report("threshold",dict(threshold=threshold,n=n))
    compare({"crossfit":correction(params,shrink=threshold)},head,"crossfit")


if __name__ == "__main__":
    main()

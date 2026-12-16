"""Remove small activations using a fixed hidden ReLU, identical on all inputs."""
from round3_eval import Head, compare, correction, solve, training


if __name__ == "__main__":
    head = Head()
    params = solve(head,*training())
    compare({"shrink":correction(params,shrink=.15)},head,"regularized")

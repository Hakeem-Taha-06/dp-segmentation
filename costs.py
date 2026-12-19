"""Segment cost models. Owner: Person 3.

Prefix sums S1 (of x) and S2 (of x squared), computed on the mean-centred signal.
    SSE(i, j)      = (S2[j] - S2[i]) - (S1[j] - S1[i])**2 / (j - i)      clamp at 0
    GaussVar(i, j) = (j - i) * ln(SSE(i, j) / (j - i) + eps)
"""


def make_cost(x, kind: str = "sse"):
    """Return an object with cost(i, j) answering in O(1). kind in {"sse", "gauss_var"}.

    TODO (Person 3)
    """
    raise NotImplementedError

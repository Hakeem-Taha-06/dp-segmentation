"""Brute-force oracle: tries every split. Owner: Person 1."""
from itertools import combinations
import numpy as np
from common import INF, CostModel, segments_from_boundaries

def brute_force(x, K, cost, min_len=1):
    """Return (best_total_cost, boundaries) by enumerating all C(n-1, K-1) splits.

    Only for small n (about 14 or less). TODO (Person 1)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    best_cost = INF
    best_boundaries = None

    # validating the input
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Signal not 1D")
    if not isinstance(K, int) or not isinstance(min_len, int):
        raise ValueError("K and min_len must be ints")
    if K < 1 or min_len < 1 or K > n or K * min_len > n:
        raise ValueError("check the boundaries for K and min_len")
    if not isinstance(cost, CostModel):
        raise TypeError("cost must provide a cost(i, j) method")


    for cuts in combinations(range(1, n), K - 1):
        boundaries = [0, *cuts, n]
        segs = segments_from_boundaries(boundaries)
    
        if any(end - start < min_len for start, end in segs):
                continue

        total = sum(cost.cost(start, end) for start, end in segs)
        if not np.isfinite(total):    
            raise ValueError("cost model returned infinity")

        if total < best_cost:
            best_cost = float(total)
            best_boundaries = boundaries
    return (best_cost, best_boundaries)

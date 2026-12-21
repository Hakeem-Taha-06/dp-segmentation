"""Brute force: try every possible split and keep the cheapest one.

This is the "obviously correct" answer that tests.py compares the DP against. It never
uses the DP. It tries C(n-1, K-1) splits, so it is only usable for small signals.
"""
from itertools import combinations

import numpy as np

from common import CostModel, segments_from_boundaries

MAX_N = 20      # C(19, 9) = 92,378 splits; much more than this gets slow


def brute_force(x, K, cost, min_len=1):
    """Return (best_total_cost, boundaries) for splitting x into K segments.

    Every split is tried: choose K-1 cut positions out of 1..n-1, add 0 and n,
    skip splits with a segment shorter than min_len, and add up the segment costs.
    With equal costs the first split found wins (the one with the earliest cuts).
    """
    try:
        x = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("signal must contain numbers only") from None
    if x.ndim != 1:
        raise ValueError(f"signal must be 1-D, got {x.ndim} dimensions")
    if x.size == 0:
        raise ValueError("signal is empty")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal contains NaN or inf values")
    for name, value in (("K", K), ("min_len", min_len)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a whole number, got {value!r}")
    n = x.size
    if K < 1 or min_len < 1:
        raise ValueError("K and min_len must be at least 1")
    if K * min_len > n:
        raise ValueError(f"K * min_len = {K * min_len} is larger than n = {n}: no split is possible")
    if n > MAX_N:
        raise ValueError(f"brute force is only for small signals (n <= {MAX_N}), got n = {n}")
    if not isinstance(cost, CostModel):
        raise TypeError("cost must provide a cost(i, j) method")

    best_cost, best_boundaries = float("inf"), None
    for cuts in combinations(range(1, n), K - 1):
        boundaries = [0, *cuts, n]
        segments = segments_from_boundaries(boundaries)
        if any(end - start < min_len for start, end in segments):
            continue
        total = sum(cost.cost(start, end) for start, end in segments)
        if total < best_cost:
            best_cost, best_boundaries = float(total), boundaries
    return best_cost, best_boundaries

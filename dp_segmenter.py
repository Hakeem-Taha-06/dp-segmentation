"""DP engine. Owner: Person 2.

Recurrence (bottom-up):
    dp[0][0] = 0, dp[0][j>0] = inf
    dp[k][j] = min over i in [(k-1)*L, j-L] of dp[k-1][i] + cost(i, j)     (L = min_len)
Backtrack from j = n: for k = K..1, i = parent[k][j], record (k, j, i), j = i.
Time O(K n^2), space O(K n).
"""
import numpy as np

from common import CostModel, SegmentationResult


def segment(x, K: int, cost: CostModel, min_len: int = 1) -> SegmentationResult:
    """STUB: returns K equal-length segments so other modules can start.

    TODO (Person 2): replace with the real DP: validation, table fill,
    parent table, backtracking, trace.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0 or K < 1 or K > n:
        raise ValueError("need 1 <= K <= len(x) and a non-empty signal")
    boundaries = [round(k * n / K) for k in range(K + 1)]
    dp = np.full((K + 1, n + 1), np.inf)
    parent = np.full((K + 1, n + 1), -1, dtype=int)
    trace = [(k, boundaries[k], boundaries[k - 1]) for k in range(K, 0, -1)]
    return SegmentationResult(boundaries, float("nan"), dp, parent, trace)


def format_trace(result: SegmentationResult) -> str:
    """TODO (Person 2): human-readable backtracking steps for printing."""
    raise NotImplementedError

"""DP engine for optimal segmentation. Owner: Person 2.

Splits a signal x[0..n-1] into exactly K consecutive segments that minimise the
total segment cost.

Recurrence (bottom-up), with L = min_len:
    dp[0][0] = 0,  dp[0][j] = inf for j > 0
    dp[k][j] = min over i in [(k-1)*L, j-L] of  dp[k-1][i] + cost(i, j)
The answer is dp[K][n]. parent[k][j] stores the best i, and backtracking from
(K, n) follows parent pointers to recover the boundaries.

Complexity: time O(K n^2) cost evaluations, space O(K n).

Design decisions, worked example and notes for the other modules are in
dp_segmentation_details.md.
"""
from __future__ import annotations

import numpy as np

from common import (
    INF,
    NO_PARENT,
    CostModel,
    SegmentationResult,
    VectorCostModel,
)

__all__ = ["segment", "format_trace", "format_table"]


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate(x, K, min_len) -> np.ndarray:
    """Check the inputs and return the signal as a 1-D float array."""
    try:
        x = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"signal must be numeric: {exc}") from exc
    if x.ndim != 1:
        raise ValueError(f"signal must be 1-D, got {x.ndim} dimensions")
    if x.size == 0:
        raise ValueError("signal is empty")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal contains NaN or inf values")
    if not _is_int(K):
        raise ValueError(f"K must be an integer, got {K!r}")
    if not _is_int(min_len):
        raise ValueError(f"min_len must be an integer, got {min_len!r}")
    n = x.size
    if K < 1:
        raise ValueError(f"K must be at least 1, got {K}")
    if min_len < 1:
        raise ValueError(f"min_len must be at least 1, got {min_len}")
    if K > n:
        raise ValueError(f"K = {K} is larger than the signal length n = {n}")
    if K * min_len > n:
        raise ValueError(
            f"K * min_len = {K * min_len} is larger than n = {n}, "
            "so no valid split exists"
        )
    return x


def _fill_tables(n: int, K: int, cost: CostModel, min_len: int):
    """Fill dp and parent bottom-up, row by row (k = 1..K)."""
    L = min_len
    dp = np.full((K + 1, n + 1), INF)
    parent = np.full((K + 1, n + 1), NO_PARENT, dtype=int)
    dp[0, 0] = 0.0
    use_vector = isinstance(cost, VectorCostModel)

    for k in range(1, K + 1):
        for j in range(k * L, n + 1):
            # Candidate start points i of the k-th segment x[i:j].
            # For k = 1 only i = 0 is reachable (dp[0][i] is inf for i > 0).
            lo = (k - 1) * L
            hi = 0 if k == 1 else j - L
            best, best_i = INF, NO_PARENT
            if use_vector:
                idx = np.arange(lo, hi + 1)
                cand = dp[k - 1, lo : hi + 1] + cost.cost_many(idx, j)
                pos = int(np.argmin(cand))  # first minimum = smallest i
                best, best_i = float(cand[pos]), lo + pos
            else:
                for i in range(lo, hi + 1):
                    c = dp[k - 1, i] + cost.cost(i, j)
                    if c < best:  # strict <, so ties keep the smallest i
                        best, best_i = c, i
            if not np.isfinite(best):
                raise ValueError(
                    f"cost model returned a non-finite value while computing dp[{k}][{j}]"
                )
            dp[k, j] = best
            parent[k, j] = best_i
    return dp, parent


def _backtrack(parent: np.ndarray, K: int, n: int):
    """Follow parent pointers from (K, n). Returns (boundaries, trace)."""
    trace: list[tuple[int, int, int]] = []
    boundaries = [n]
    j = n
    for k in range(K, 0, -1):
        i = int(parent[k, j])
        if i == NO_PARENT:  # cannot happen if _fill_tables succeeded
            raise RuntimeError(f"backtracking reached undefined parent at ({k}, {j})")
        trace.append((k, j, i))
        boundaries.append(i)
        j = i
    boundaries.reverse()
    return boundaries, trace


def segment(x, K: int, cost: CostModel, min_len: int = 1) -> SegmentationResult:
    """Split x into exactly K segments of at least min_len samples, minimising total cost.

    `cost` must be built from the same signal x (the engine cannot check this).
    Raises ValueError on invalid input and TypeError if `cost` has no cost() method.
    """
    x = _validate(x, K, min_len)
    if not isinstance(cost, CostModel):
        raise TypeError("cost must provide a cost(i, j) method")
    n = x.size
    dp, parent = _fill_tables(n, K, cost, min_len)
    boundaries, trace = _backtrack(parent, K, n)
    return SegmentationResult(boundaries, float(dp[K, n]), dp, parent, trace)


def format_trace(result: SegmentationResult) -> str:
    """Human-readable backtracking steps, for printing."""
    lines = [f"Backtracking from dp[{result.K}][{result.n}] = {result.total_cost:.6g}"]
    for step, (k, j, i) in enumerate(result.trace, start=1):
        seg_cost = result.dp[k, j] - result.dp[k - 1, i]
        unit = "sample" if j - i == 1 else "samples"
        lines.append(
            f"Step {step}: k={k}, j={j} -> segment x[{i}:{j}] ({j - i} {unit}), "
            f"cost {seg_cost:.6g}, from dp[{k - 1}][{i}]"
        )
    lines.append(f"Boundaries: {result.boundaries}")
    return "\n".join(lines)


def format_table(result: SegmentationResult, max_n: int = 20) -> str:
    """The dp table as text for small signals. Cells on the backtrack path end with '*'."""
    if result.n > max_n:
        raise ValueError(
            f"signal length {result.n} is larger than max_n = {max_n}; "
            "raise max_n if you really want the full table"
        )
    path = {(0, 0)} | {(k, j) for k, j, _ in result.trace}

    def cell(k: int, j: int) -> str:
        v = result.dp[k, j]
        text = "inf" if np.isinf(v) else f"{v:.3g}"
        return text + ("*" if (k, j) in path else "")

    rows = [[f"k={k}"] + [cell(k, j) for j in range(result.n + 1)] for k in range(result.K + 1)]
    header = ["j"] + [str(j) for j in range(result.n + 1)]
    width = max(len(c) for row in [header] + rows for c in row)
    return "\n".join(" ".join(c.rjust(width) for c in row) for row in [header] + rows)

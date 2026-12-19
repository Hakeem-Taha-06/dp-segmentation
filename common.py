"""Shared contract for the DP segmentation project.

Owner: Person 2. Change this file only after telling all five people.

Conventions
-----------
* Everything is 0-based. A segment is the half-open slice x[a:b].
* ``boundaries`` is a list of K+1 strictly increasing ints: [0, b1, ..., n].
  Segment k (1-based) is x[boundaries[k-1] : boundaries[k]].
* ``dp`` and ``parent`` have shape (K+1, n+1).
  ``dp[k][j]`` is the best cost of splitting the first j samples into k segments.
  Infeasible dp cells hold INF; undefined parent cells hold NO_PARENT (-1).
* ``trace`` lists the backtracking steps in the order they happen (k = K first).
  Each step is (k, j, i): the k-th segment is x[i:j], reached from dp[k-1][i].
* Invalid input raises ValueError with a clear message.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

INF = float("inf")
NO_PARENT = -1


def segments_from_boundaries(boundaries: list[int]) -> list[tuple[int, int]]:
    """Turn [0, b1, ..., n] into [(0, b1), (b1, b2), ..., (b(K-1), n)] (half-open)."""
    return [(boundaries[k], boundaries[k + 1]) for k in range(len(boundaries) - 1)]


@dataclass(eq=False)  # eq=False: the numpy fields make automatic == ambiguous
class SegmentationResult:
    """Output of ``segment()``. Checked for internal consistency on creation."""

    boundaries: list[int]               # length K+1, [0, ..., n]
    total_cost: float                   # dp[K][n]
    dp: np.ndarray                      # (K+1, n+1)
    parent: np.ndarray                  # (K+1, n+1), ints, NO_PARENT where undefined
    trace: list[tuple[int, int, int]]   # backtrack steps (k, j, i): x[i:j] is the k-th segment

    def __post_init__(self) -> None:
        b = self.boundaries
        if len(b) < 2:
            raise ValueError("boundaries needs at least 2 entries (K >= 1)")
        if b[0] != 0:
            raise ValueError(f"boundaries must start at 0, got {b[0]}")
        if any(b[k] >= b[k + 1] for k in range(len(b) - 1)):
            raise ValueError(f"boundaries must be strictly increasing, got {b}")

        expected = (self.K + 1, self.n + 1)
        if self.dp.shape != expected:
            raise ValueError(f"dp has shape {self.dp.shape}, expected {expected}")
        if self.parent.shape != expected:
            raise ValueError(f"parent has shape {self.parent.shape}, expected {expected}")

        if len(self.trace) != self.K:
            raise ValueError(f"trace has {len(self.trace)} steps, expected K = {self.K}")
        for step, (k, j, i) in enumerate(self.trace):
            if k != self.K - step:
                raise ValueError(f"trace step {step} has k = {k}, expected {self.K - step}")
            if b[k] != j or b[k - 1] != i:
                raise ValueError(
                    f"trace step {step} (k={k}, j={j}, i={i}) disagrees with boundaries {b}"
                )

    @property
    def K(self) -> int:
        """Number of segments."""
        return len(self.boundaries) - 1

    @property
    def n(self) -> int:
        """Signal length."""
        return self.boundaries[-1]

    @property
    def segments(self) -> list[tuple[int, int]]:
        """Half-open (start, end) pairs, one per segment, in signal order."""
        return segments_from_boundaries(self.boundaries)

    @property
    def change_points(self) -> list[int]:
        """The K-1 interior boundaries (what you compare against true change points)."""
        return self.boundaries[1:-1]


@runtime_checkable
class CostModel(Protocol):
    """Implemented by costs.py (Person 3)."""

    def cost(self, i: int, j: int) -> float:
        """Cost of x[i:j], with 0 <= i < j <= n, answered in O(1)."""
        ...


@runtime_checkable
class VectorCostModel(CostModel, Protocol):
    """Optional speed-up: a cost model that can price many start points at once."""

    def cost_many(self, i: np.ndarray, j: int) -> np.ndarray:
        """Costs of x[i[0]:j], x[i[1]:j], ... for an int array i with all i < j."""
        ...

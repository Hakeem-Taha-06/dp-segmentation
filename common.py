"""Shared contract. Owner: Person 2. Change only after telling all five people.

Conventions
-----------
* Everything is 0-based. A segment is the half-open slice x[a:b].
* boundaries is a list of K+1 strictly increasing ints: [0, b1, ..., n].
* dp and parent have shape (K+1, n+1). Infeasible dp cells hold inf,
  undefined parent cells hold -1.
* Invalid input raises ValueError with a clear message.
"""
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class SegmentationResult:
    boundaries: list[int]              # length K+1, [0, ..., n]
    total_cost: float                  # dp[K][n]
    dp: np.ndarray                     # (K+1, n+1)
    parent: np.ndarray                 # (K+1, n+1), ints, -1 where undefined
    trace: list[tuple[int, int, int]]  # backtrack steps (k, j, i): x[i:j] is the k-th segment


class CostModel(Protocol):
    """Implemented by costs.py (Person 3)."""

    def cost(self, i: int, j: int) -> float:
        """Cost of x[i:j], with i < j, in O(1)."""
        ...

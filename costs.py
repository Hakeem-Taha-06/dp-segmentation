"""Segment cost models. Owner: Person 3.

A cost model answers one question in O(1): "how bad is it to treat x[i:j] as ONE segment?"
A low cost means the slice looks like a single steady regime; a high cost means it mixes
two different regimes and should probably be cut.

Two models are provided (both follow the CostModel protocol in common.py):

    SSE(i, j)      = sum over x[i:j] of (value - mean of the slice)^2
                   = (S2[j] - S2[i]) - (S1[j] - S1[i])**2 / (j - i)        clamped at 0
    GaussVar(i, j) = (j - i) * ln( SSE(i, j) / (j - i) + eps )

S1 and S2 are prefix sums of the (mean-centred) signal and of its square:
    S1[t] = x[0] + ... + x[t-1],   S2[t] = x[0]^2 + ... + x[t-1]^2,   S1[0] = S2[0] = 0
so any slice sum is one subtraction: sum(x[i:j]) = S1[j] - S1[i].

* "sse" finds changes in the MEAN (the level jumps), e.g. an ECG heart-rate step.
* "gauss_var" finds changes in the VARIANCE (the signal starts shaking harder),
  e.g. an EEG seizure: still centred on zero, but much larger amplitude.
  SSE / length is the slice variance; the log turns "variance" into the negative
  Gaussian log-likelihood of the slice (up to constants), which is the standard
  change-in-variance cost.

eps (variance floor) for gauss_var
----------------------------------
A 1-sample slice has variance 0, and ln(0) = -inf. Even a tiny absolute eps would make
very short slices extremely "cheap", so the DP would be rewarded for cutting off single
samples. eps is therefore RELATIVE to the signal: eps = 1e-3 * var(x) (plus 1e-12 so a
constant signal still works). Use min_len >= 5 with gauss_var for the same reason.

Run ``python costs.py`` to check every cost against a direct numpy calculation.
"""
from __future__ import annotations

import numpy as np

__all__ = ["SSECost", "GaussVarCost", "make_cost", "COST_KINDS"]

COST_KINDS = ("sse", "gauss_var")
RELATIVE_EPS = 1e-3      # variance floor as a fraction of var(x), gauss_var only
ABSOLUTE_EPS = 1e-12     # keeps the floor above 0 for a constant signal


def _as_signal(x) -> np.ndarray:
    """Validate the signal and return it as a 1-D float array."""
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
    return x


class SSECost:
    """Sum of squared deviations from the slice mean. Detects mean shifts.

    Preprocessing: one O(n) pass to build the prefix sums. Each query: O(1).
    """

    def __init__(self, x) -> None:
        x = _as_signal(x)
        self.n = x.size
        # Centring does not change any SSE (it only shifts every value by the same
        # amount) but keeps the prefix sums small, which reduces rounding error.
        xc = x - x.mean()
        self.S1 = np.concatenate(([0.0], np.cumsum(xc)))
        self.S2 = np.concatenate(([0.0], np.cumsum(xc * xc)))

    def _check(self, i: int, j: int) -> None:
        if not (0 <= i < j <= self.n):
            raise ValueError(f"cost(i={i}, j={j}) needs 0 <= i < j <= n = {self.n}")

    def cost(self, i: int, j: int) -> float:
        """SSE of x[i:j]."""
        self._check(i, j)
        s = self.S1[j] - self.S1[i]          # sum of the slice
        q = self.S2[j] - self.S2[i]          # sum of squares of the slice
        return max(q - s * s / (j - i), 0.0)  # clamp: rounding can give -1e-15

    def cost_many(self, i: np.ndarray, j: int) -> np.ndarray:
        """SSE of x[i[0]:j], x[i[1]:j], ... in one numpy call (used automatically by the engine)."""
        i = np.asarray(i, dtype=int)
        m = j - i
        s = self.S1[j] - self.S1[i]
        q = self.S2[j] - self.S2[i]
        return np.maximum(q - s * s / m, 0.0)


class GaussVarCost(SSECost):
    """(slice length) * ln(slice variance + eps). Detects variance (amplitude) changes."""

    def __init__(self, x) -> None:
        super().__init__(x)
        var_x = self.S2[-1] / self.n          # variance of the whole (centred) signal
        self.eps = RELATIVE_EPS * var_x + ABSOLUTE_EPS

    def cost(self, i: int, j: int) -> float:
        m = j - i
        return m * float(np.log(super().cost(i, j) / m + self.eps))

    def cost_many(self, i: np.ndarray, j: int) -> np.ndarray:
        i = np.asarray(i, dtype=int)
        m = j - i
        return m * np.log(super().cost_many(i, j) / m + self.eps)


def make_cost(x, kind: str = "sse"):
    """Return a cost model for signal x. kind is "sse" (mean shifts) or "gauss_var" (variance shifts).

    Build it from the SAME signal you pass to segment().
    """
    if kind == "sse":
        return SSECost(x)
    if kind == "gauss_var":
        return GaussVarCost(x)
    raise ValueError(f"unknown cost kind {kind!r}; choose one of {COST_KINDS}")


# ----------------------------------------------------------------------------------------
# Self-check: python costs.py
# Compares every O(1) answer with a slow, obviously-correct numpy calculation.
# ----------------------------------------------------------------------------------------
def _self_check(trials: int = 2000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        n = int(rng.integers(1, 60))
        x = rng.normal(rng.normal(0, 50), rng.uniform(0.01, 20), size=n)
        i = int(rng.integers(0, n))
        j = int(rng.integers(i + 1, n + 1))
        seg = x[i:j]
        sse_direct = float(np.sum((seg - seg.mean()) ** 2))   # = len * np.var(seg)
        sse = make_cost(x, "sse")
        gv = make_cost(x, "gauss_var")
        gv_direct = (j - i) * np.log(sse_direct / (j - i) + gv.eps)
        for got, want in ((sse.cost(i, j), sse_direct), (gv.cost(i, j), gv_direct)):
            err = abs(got - want) / max(1.0, abs(want))
            worst = max(worst, err)
            assert err < 1e-8, (n, i, j, got, want)
        idx = np.arange(0, j)                                   # vector path == scalar path
        assert np.allclose(sse.cost_many(idx, j), [sse.cost(a, j) for a in idx])
        assert np.allclose(gv.cost_many(idx, j), [gv.cost(a, j) for a in idx])

    # Fixed, hand-checkable values (the n = 6 example from dp_segmentation_details.md)
    sse = make_cost([1, 1, 2, 9, 10, 9], "sse")
    assert abs(sse.cost(0, 3) - 2 / 3) < 1e-12      # [1,1,2]: mean 4/3, SSE 2/3
    assert abs(sse.cost(3, 6) - 2 / 3) < 1e-12      # [9,10,9]
    assert sse.cost(0, 1) == 0.0                    # one sample is always 0
    assert make_cost([5.0] * 8, "sse").cost(0, 8) == 0.0
    assert np.isfinite(make_cost([5.0] * 8, "gauss_var").cost(0, 8))   # constant signal OK

    for bad in ([], [1.0, float("nan")], [[1, 2], [3, 4]]):
        try:
            make_cost(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"make_cost({bad!r}) should raise ValueError")
    for bad_kind in ("SSE", "var", ""):
        try:
            make_cost([1, 2, 3], bad_kind)
        except ValueError:
            pass
        else:
            raise AssertionError(f"kind {bad_kind!r} should raise ValueError")
    for i, j in ((0, 0), (2, 1), (-1, 2), (0, 4)):
        try:
            make_cost([1, 2, 3]).cost(i, j)
        except ValueError:
            pass
        else:
            raise AssertionError(f"cost({i}, {j}) on n = 3 should raise ValueError")
    print(f"costs.py self-check passed: {trials} random slices, worst relative error {worst:.1e}")


if __name__ == "__main__":
    _self_check()

"""Tests for the whole pipeline.  Run with:  python tests.py

    1. correctness   small signals whose answer can be checked by hand, plus synthetic EEG/ECG-like signals
    2. edge cases    K = 1, K = n, n = 1, constant signal (ties), a min_len that changes the answer
    3. bad input     empty, NaN, inf, wrong K or min_len: each must raise a clear error
    4. stress        500 random small signals: the DP must find the same lowest cost as brute force

The script stops at the first failing group, prints what failed, and exits with status 1.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np

from brute_force import brute_force
from common import segments_from_boundaries
from costs import COST_KINDS, make_cost
from data_loader import downsample, load_signal
from dp_segmenter import format_table, format_trace, segment
from synthetic import make_synthetic


def close(a: float, b: float) -> bool:
    """Equal up to rounding error."""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def raises(error, function, *args) -> None:
    """Fail unless function(*args) raises the given error type."""
    try:
        function(*args)
    except error:
        return
    except Exception as exc:
        raise AssertionError(f"{function.__name__}{args!r}: expected {error.__name__}, "
                             f"got {type(exc).__name__}: {exc}") from None
    raise AssertionError(f"{function.__name__}{args!r}: expected {error.__name__}, nothing was raised")


def check_result(x, K, cost, min_len, result) -> None:
    """Check everything a correct SegmentationResult must satisfy, and compare with brute force."""
    n = len(x)
    b = result.boundaries
    assert len(b) == K + 1 and b[0] == 0 and b[-1] == n, f"bad boundaries {b}"
    segments = segments_from_boundaries(b)
    assert all(end - start >= min_len for start, end in segments), f"segment shorter than {min_len}: {b}"
    # The total must equal the sum of the segment costs, and the corner of the table.
    recomputed = sum(cost.cost(start, end) for start, end in segments)
    assert close(result.total_cost, recomputed), f"total {result.total_cost} but segments add to {recomputed}"
    assert close(result.dp[K, n], result.total_cost), "dp[K][n] differs from total_cost"
    # Every backtracking step must follow a parent pointer and satisfy the recurrence.
    for k, j, i in result.trace:
        assert result.parent[k, j] == i, f"trace step ({k}, {j}, {i}) but parent[{k}][{j}] = {result.parent[k, j]}"
        assert close(result.dp[k, j], result.dp[k - 1, i] + cost.cost(i, j)), f"recurrence fails at dp[{k}][{j}]"
    # Brute force may pick a different split when two are equally good, but never a cheaper one.
    best, _ = brute_force(x, K, cost, min_len)
    assert close(result.total_cost, best), f"DP cost {result.total_cost} but brute force found {best}"


# ----------------------------------------------------------------------------------------
# 1. Correctness
# ----------------------------------------------------------------------------------------
def test_correctness() -> None:
    hand_checked = [
        # signal, K, expected boundaries, expected total cost (sse)
        ([1, 1, 2, 9, 10, 9], 2, [0, 3, 6], 4 / 3),            # tiny6: 2/3 + 2/3
        ([2, 2, 3, 8, 9, 8, 1, 2], 3, [0, 3, 6, 8], 11 / 6),   # tiny8: 2/3 + 2/3 + 1/2
        ([1, 1, 5, 5], 2, [0, 2, 4], 0.0),                     # two flat pieces cost nothing
    ]
    for values, K, want_b, want_cost in hand_checked:
        x = np.array(values, dtype=float)
        cost = make_cost(x, "sse")
        result = segment(x, K, cost)
        assert result.boundaries == want_b, f"{values}: boundaries {result.boundaries}, expected {want_b}"
        assert close(result.total_cost, want_cost), f"{values}: cost {result.total_cost}, expected {want_cost}"
        check_result(x, K, cost, 1, result)
    tiny6 = segment([1, 1, 2, 9, 10, 9], 2, make_cost([1, 1, 2, 9, 10, 9], "sse"))
    assert "Boundaries: [0, 3, 6]" in format_trace(tiny6)
    assert "1.33*" in format_table(tiny6)

    # Synthetic signals with known change points: the cuts must land close to them.
    cases = [
        # n, true boundaries, regimes, noise, seed, K, cost, min_len, allowed error
        (400, [0, 200, 400], ["baseline", "seizure"], 1.0, 10, 2, "gauss_var", 5, 10),
        (600, [0, 200, 400, 600], ["baseline", "seizure", "baseline"], 1.0, 20, 3, "gauss_var", 5, 10),
        (450, [0, 150, 300, 450], ["baseline", "high", "low"], 0.5, 30, 3, "sse", 5, 5),
    ]
    for n, true_b, regimes, noise, seed, K, kind, min_len, allowed in cases:
        x, true_b = make_synthetic(n, true_b, regimes, noise, seed)
        found = segment(x, K, make_cost(x, kind), min_len).change_points
        errors = [abs(f - t) for f, t in zip(found, true_b[1:-1])]
        assert max(errors) <= allowed, f"{regimes} ({kind}): found {found}, true {true_b[1:-1]}"
    print("PASS 1 correctness: 3 hand-checked signals, 3 synthetic signals")


# ----------------------------------------------------------------------------------------
# 2. Edge cases
# ----------------------------------------------------------------------------------------
def test_edge_cases() -> None:
    x = np.array([1.0, 3.0, 2.0, 8.0, 7.0])
    n = x.size
    for kind in COST_KINDS:
        cost = make_cost(x, kind)
        one = segment(x, 1, cost)                       # K = 1: the whole signal is one segment
        assert one.boundaries == [0, n]
        check_result(x, 1, cost, 1, one)
        each = segment(x, n, cost)                      # K = n: every sample is its own segment
        assert each.boundaries == list(range(n + 1))
        check_result(x, n, cost, 1, each)
        single = np.array([42.0])                       # n = 1
        check_result(single, 1, make_cost(single, kind), 1, segment(single, 1, make_cost(single, kind)))

    # Constant signal: many splits are equally good. Any of them is accepted.
    flat = np.full(8, 5.0)
    for kind in COST_KINDS:
        cost = make_cost(flat, kind)
        check_result(flat, 3, cost, 1, segment(flat, 3, cost))

    # min_len that changes the answer: without it the best cut isolates the last 2 samples.
    x = np.array([1.0, 1, 1, 1, 9, 1])
    cost = make_cost(x, "sse")
    free, forced = segment(x, 2, cost, 1), segment(x, 2, cost, 3)
    assert free.boundaries == [0, 4, 6] and close(free.total_cost, 32.0)
    assert forced.boundaries == [0, 3, 6] and close(forced.total_cost, 128 / 3)
    check_result(x, 2, cost, 3, forced)

    # The helpers of Person 1: loading, downsampling, synthetic signals.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "good.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write("1.5\n-2.25\n3.0\n4.75\n")
        assert np.allclose(load_signal(path), [1.5, -2.25, 3.0, 4.75])
    assert np.allclose(downsample([1, 2, 3, 4], max_n=10), [1, 2, 3, 4])
    assert len(downsample(np.linspace(0, 100, 5000), max_n=2000)) <= 2000
    first = make_synthetic(100, [0, 50, 100], ["baseline", "seizure"], 0.8, 99)
    again = make_synthetic(100, [0, 50, 100], ["baseline", "seizure"], 0.8, 99)
    assert np.array_equal(first[0], again[0]), "same seed must give the same signal"
    print("PASS 2 edge cases: K=1, K=n, n=1, ties, binding min_len, loader, downsample, synthetic")


# ----------------------------------------------------------------------------------------
# 3. Bad input
# ----------------------------------------------------------------------------------------
def test_bad_input() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    cost = make_cost(x, "sse")
    for function in (segment, brute_force):
        for args in (
            ([], 1, cost),                  # empty signal
            ([1.0, np.nan, 2.0], 1, cost),  # NaN
            ([1.0, np.inf, 2.0], 1, cost),  # infinity
            ([[1, 2], [3, 4]], 1, cost),    # 2-D
            (["a", "b"], 1, cost),          # not numbers
            (x, 0, cost),                   # K too small
            (x, 5, cost),                   # K larger than n
            (x, 2.5, cost),                 # K not a whole number
            (x, True, cost),                # K is a bool
            (x, 3, cost, 2),                # K * min_len > n: impossible lengths
            (x, 2, cost, 0),                # min_len too small
        ):
            raises(ValueError, function, *args)
        raises(TypeError, function, x, 2, object())     # not a cost model
    raises(ValueError, brute_force, np.zeros(30), 2, make_cost(np.zeros(30)))   # too long for brute force

    with tempfile.TemporaryDirectory() as folder:
        for name, content in (("empty.csv", ""), ("nan.csv", "1\nnan\n3\n"), ("inf.csv", "1\ninf\n3\n"),
                              ("text.csv", "header\n1\n2\n"), ("two_columns.csv", "1,2\n3,4\n")):
            path = os.path.join(folder, name)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            raises(ValueError, load_signal, path)
    raises(ValueError, make_synthetic, 10, [0, 5, 5, 10], ["baseline", "high", "low"], 1.0, 0)
    raises(ValueError, make_synthetic, 10, [0, 10], ["unknown"], 1.0, 0)
    raises(ValueError, make_synthetic, 10, [0, 10], ["baseline"], -0.5, 0)
    print("PASS 3 bad input: every invalid input raises a clear error")


# ----------------------------------------------------------------------------------------
# 4. Stress test against brute force
# ----------------------------------------------------------------------------------------
def test_stress(trials: int = 500, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        n = int(rng.integers(1, 15))                    # n <= 14
        K = int(rng.integers(1, min(n, 6) + 1))
        min_len = int(rng.integers(1, n // K + 1))
        kind = COST_KINDS[trial % 2]
        shape = trial % 4                               # mix of signals, including ties
        if shape == 0:
            x = rng.normal(0, 5, n)
        elif shape == 1:
            x = rng.uniform(-10, 10, n)
        elif shape == 2:
            x = rng.integers(-3, 4, n).astype(float)    # many repeated values
        else:
            x = np.full(n, float(rng.integers(-5, 6)))  # constant
        cost = make_cost(x, kind)
        try:
            check_result(x, K, cost, min_len, segment(x, K, cost, min_len))
        except AssertionError as exc:
            raise AssertionError(f"trial {trial} (seed {seed}): n={n}, K={K}, min_len={min_len}, "
                                 f"cost={kind}, x={np.round(x, 4).tolist()}\n  {exc}") from None
    print(f"PASS 4 stress: {trials} random signals (n <= 14, sse and gauss_var) match brute force")


def main() -> int:
    for test in (test_correctness, test_edge_cases, test_bad_input, test_stress):
        try:
            test()
        except AssertionError as exc:
            print(f"FAIL {test.__name__}: {exc}")
            return 1
    print("\nALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

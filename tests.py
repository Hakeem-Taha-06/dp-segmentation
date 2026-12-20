"""Automated test suite for DP segmentation. Owner: Person 1.

Covers:
  * Correctness cases: tiny hand-checkable arrays (tiny6, tiny8), 2-regime K=2
    synthetic signal, 3-regime K=3 synthetic signals (variance shift & mean shift).
  * Edge cases: K=1, K=n, n=1, constant signal (sse and gauss_var), tight
    K * min_len == n, data loading, downsampling, and synthetic reproducibility.
  * Error handling: ValueError / TypeError on invalid inputs to segment(),
    brute_force(), load_signal(), and make_synthetic().
  * Stress test: 500 random arrays (n <= 14) comparing DP total cost against
    the brute-force oracle on both sse and gauss_var.

Run with:  python tests.py
"""
from __future__ import annotations

import os
import tempfile
import numpy as np

from brute_force import brute_force
from common import segments_from_boundaries
from costs import COST_KINDS, make_cost
from data_loader import downsample, load_signal
from dp_segmenter import format_table, format_trace, segment
from synthetic import make_synthetic

COST_TOL = 1e-9


def _assert_raises(exc_type, fn, *args, **kwargs) -> None:
    """Fail if fn(*args, **kwargs) does not raise exc_type."""
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as exc:
        raise AssertionError(
            f"expected {exc_type.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"expected {exc_type.__name__}, but no exception was raised")


# -----------------------------------------------------------------------------
# 1. Correctness cases (>= 3 required)
# -----------------------------------------------------------------------------
def test_correctness() -> None:
    """Verify exact answers on tiny hand-checked arrays and recovery on 2- and 3-regime signals."""
    # Case 1a: tiny hand-checkable array (n=6, K=2, SSE)
    # x = [1, 1, 2 | 9, 10, 9] -> SSE(0,3) = 2/3, SSE(3,6) = 2/3, total = 4/3
    tiny6 = np.array([1.0, 1.0, 2.0, 9.0, 10.0, 9.0])
    cost6 = make_cost(tiny6, "sse")
    res6 = segment(tiny6, 2, cost6, min_len=1)
    bf_cost6, bf_bounds6 = brute_force(tiny6, 2, cost6, min_len=1)
    assert res6.boundaries == [0, 3, 6], f"tiny6 boundaries: {res6.boundaries}"
    assert bf_bounds6 == [0, 3, 6], f"tiny6 bf boundaries: {bf_bounds6}"
    assert abs(res6.total_cost - 4.0 / 3.0) < COST_TOL
    assert abs(res6.total_cost - bf_cost6) < COST_TOL
    assert abs(res6.dp[2, 6] - res6.total_cost) < COST_TOL
    assert "Boundaries: [0, 3, 6]" in format_trace(res6)
    assert "1.33*" in format_table(res6)

    # Case 1b: tiny hand-checkable array for slides/demo (n=8, K=3, SSE)
    # x = [2, 2, 3 | 8, 9, 8 | 1, 2] -> SSEs 2/3 + 2/3 + 1/2 = 11/6
    tiny8 = np.array([2.0, 2.0, 3.0, 8.0, 9.0, 8.0, 1.0, 2.0])
    cost8 = make_cost(tiny8, "sse")
    res8 = segment(tiny8, 3, cost8, min_len=1)
    bf_cost8, bf_bounds8 = brute_force(tiny8, 3, cost8, min_len=1)
    assert res8.boundaries == [0, 3, 6, 8], f"tiny8 boundaries: {res8.boundaries}"
    assert bf_bounds8 == [0, 3, 6, 8]
    assert abs(res8.total_cost - 11.0 / 6.0) < COST_TOL
    assert abs(res8.total_cost - bf_cost8) < COST_TOL

    # Case 2: 2-regime EEG-like synthetic signal (K=2, quiet baseline -> seizure burst)
    x2, true_b2 = make_synthetic(
        n=400,
        boundaries=[0, 200, 400],
        regimes=["baseline", "seizure"],
        noise=1.0,
        seed=10,
    )
    res2 = segment(x2, 2, make_cost(x2, "gauss_var"), min_len=5)
    assert res2.K == 2 and res2.boundaries[0] == 0 and res2.boundaries[-1] == 400
    err2 = abs(res2.change_points[0] - true_b2[1])
    assert err2 <= 10, f"2-regime EEG boundary too far from truth: found={res2.boundaries}, true={true_b2}"

    # Case 3a: 3-regime EEG-like synthetic signal (K=3, quiet -> seizure -> quiet)
    x3_eeg, true_b3_eeg = make_synthetic(
        n=600,
        boundaries=[0, 200, 400, 600],
        regimes=["baseline", "seizure", "baseline"],
        noise=1.0,
        seed=20,
    )
    res3_eeg = segment(x3_eeg, 3, make_cost(x3_eeg, "gauss_var"), min_len=5)
    for found_cp, true_cp in zip(res3_eeg.change_points, true_b3_eeg[1:-1]):
        assert abs(found_cp - true_cp) <= 10, (
            f"3-regime EEG boundary error too large: found={res3_eeg.boundaries}, true={true_b3_eeg}"
        )

    # Case 3b: 3-regime mean-shift synthetic signal (K=3, baseline -> high -> low, SSE)
    x3_lvl, true_b3_lvl = make_synthetic(
        n=450,
        boundaries=[0, 150, 300, 450],
        regimes=["baseline", "high", "low"],
        noise=0.5,
        seed=30,
    )
    res3_lvl = segment(x3_lvl, 3, make_cost(x3_lvl, "sse"), min_len=5)
    for found_cp, true_cp in zip(res3_lvl.change_points, true_b3_lvl[1:-1]):
        assert abs(found_cp - true_cp) <= 5, (
            f"3-regime level boundary error too large: found={res3_lvl.boundaries}, true={true_b3_lvl}"
        )

    print("PASS test_correctness (tiny6, tiny8, 2-regime EEG, 3-regime EEG, 3-regime levels)")


# -----------------------------------------------------------------------------
# 2. Edge cases (valid inputs that must succeed)
# -----------------------------------------------------------------------------
def test_edge_cases() -> None:
    """Verify boundary conditions: K=1, K=n, n=1, constant signal, tight min_len, data utils."""
    x = np.array([1.0, 3.0, 2.0, 8.0, 7.0])
    n = len(x)

    for kind in COST_KINDS:
        c = make_cost(x, kind)

        # K = 1: whole signal is a single segment
        r1 = segment(x, 1, c, min_len=1)
        bf1_cost, bf1_b = brute_force(x, 1, c, min_len=1)
        assert r1.boundaries == [0, n] and bf1_b == [0, n]
        assert abs(r1.total_cost - c.cost(0, n)) < COST_TOL
        assert abs(r1.total_cost - bf1_cost) < COST_TOL

        # K = n: every sample is its own segment
        rn = segment(x, n, c, min_len=1)
        bfn_cost, bfn_b = brute_force(x, n, c, min_len=1)
        assert rn.boundaries == list(range(n + 1)) and bfn_b == list(range(n + 1))
        assert abs(rn.total_cost - bfn_cost) < COST_TOL

    # n = 1, K = 1 (single-sample signal)
    x_one = np.array([42.0])
    for kind in COST_KINDS:
        c_one = make_cost(x_one, kind)
        r_one = segment(x_one, 1, c_one, min_len=1)
        bf_one_cost, bf_one_b = brute_force(x_one, 1, c_one, min_len=1)
        assert r_one.boundaries == [0, 1] and bf_one_b == [0, 1]
        assert np.isfinite(r_one.total_cost)
        assert abs(r_one.total_cost - bf_one_cost) < COST_TOL

    # Constant signal: finite on both costs, tie-breaking picks earliest cuts [0, 1, 2, 8]
    x_const = np.full(8, 5.0)
    for kind in COST_KINDS:
        c_const = make_cost(x_const, kind)
        r_const = segment(x_const, 3, c_const, min_len=1)
        bf_c, _ = brute_force(x_const, 3, c_const, min_len=1)
        assert np.isfinite(r_const.total_cost)
        assert abs(r_const.total_cost - bf_c) < COST_TOL
        if kind == "sse":
            assert r_const.boundaries == [0, 1, 2, 8]
            assert abs(r_const.total_cost) < COST_TOL

    # Tightest feasible min_len: K * min_len == n forces exact equal-length segments
    x_tight = np.array([1.0, 2.0, 9.0, 8.0, 3.0, 4.0])
    c_tight = make_cost(x_tight, "sse")
    r_tight = segment(x_tight, 3, c_tight, min_len=2)
    bf_t_cost, bf_t_b = brute_force(x_tight, 3, c_tight, min_len=2)
    assert r_tight.boundaries == [0, 2, 4, 6] and bf_t_b == [0, 2, 4, 6]
    assert abs(r_tight.total_cost - bf_t_cost) < COST_TOL

    # Data loader + downsampler valid paths
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "valid.csv")
        with open(csv_path, "w", encoding="utf-8-sig") as f:
            f.write("1.5\n-2.25\n3.0\n4.75\n")
        loaded = load_signal(csv_path)
        assert loaded.ndim == 1 and loaded.dtype == float
        assert np.allclose(loaded, [1.5, -2.25, 3.0, 4.75])

    short_ds = downsample([1, 2, 3, 4], max_n=10)
    assert np.allclose(short_ds, [1.0, 2.0, 3.0, 4.0])
    long_sig = np.linspace(0.0, 100.0, 5000)
    long_ds = downsample(long_sig, max_n=2000)
    assert long_ds.ndim == 1 and len(long_ds) <= 2000 and np.all(np.isfinite(long_ds))

    # Synthetic reproducibility with fixed seed
    s1, b1 = make_synthetic(100, [0, 50, 100], ["baseline", "seizure"], noise=0.8, seed=99)
    s2, b2 = make_synthetic(100, [0, 50, 100], ["baseline", "seizure"], noise=0.8, seed=99)
    assert np.array_equal(s1, s2) and b1 == b2 == [0, 50, 100]

    print("PASS test_edge_cases (K=1, K=n, n=1, constant, tight min_len, loader, downsample)")


# -----------------------------------------------------------------------------
# 3. Error handling (invalid inputs must raise ValueError / TypeError)
# -----------------------------------------------------------------------------
def test_error_handling() -> None:
    """Verify clear ValueError / TypeError on invalid inputs across engine, oracle, loader, synthetic."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    c = make_cost(x, "sse")

    # Invalid segment() calls
    _assert_raises(ValueError, segment, x, 0, c)                  # K < 1
    _assert_raises(ValueError, segment, x, -2, c)                 # K < 1
    _assert_raises(ValueError, segment, x, 5, c)                  # K > n
    _assert_raises(ValueError, segment, x, 2, c, 0)               # min_len < 1
    _assert_raises(ValueError, segment, x, 3, c, 2)               # K * min_len > n
    _assert_raises(ValueError, segment, [], 1, c)                 # empty signal
    _assert_raises(ValueError, segment, [[1, 2], [3, 4]], 1, c)   # 2-D signal
    _assert_raises(ValueError, segment, [1.0, np.nan, 2.0], 1, c) # NaN
    _assert_raises(ValueError, segment, [1.0, np.inf, 2.0], 1, c) # inf
    _assert_raises(ValueError, segment, ["a", "b"], 1, c)         # non-numeric
    _assert_raises(ValueError, segment, x, 2.5, c)                # non-int K
    _assert_raises(ValueError, segment, x, True, c)               # bool K
    _assert_raises(TypeError, segment, x, 2, object())            # invalid cost model

    # Invalid brute_force() calls
    _assert_raises(ValueError, brute_force, x, 0, c)
    _assert_raises(ValueError, brute_force, x, 5, c)
    _assert_raises(ValueError, brute_force, x, 3, c, 2)
    _assert_raises(ValueError, brute_force, [], 1, c)
    _assert_raises(ValueError, brute_force, [1.0, np.nan], 1, c)
    _assert_raises(TypeError, brute_force, x, 2, object())

    # Invalid load_signal() files
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_files = {
            "empty.csv": "",
            "nan.csv": "1.0\nnan\n3.0\n",
            "inf.csv": "1.0\ninf\n3.0\n",
            "text.csv": "header\n1.0\n2.0\n",
            "two_col.csv": "1.0,2.0\n3.0,4.0\n",
        }
        for name, content in bad_files.items():
            path = os.path.join(tmpdir, name)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            _assert_raises(ValueError, load_signal, path)

    # Invalid make_synthetic() calls
    _assert_raises(ValueError, make_synthetic, 0, [0], [], 1.0, 0)
    _assert_raises(ValueError, make_synthetic, 10, [0, 5, 5, 10], ["baseline", "high", "low"], 1.0, 0)
    _assert_raises(ValueError, make_synthetic, 10, [0, 10], ["baseline", "high"], 1.0, 0)
    _assert_raises(ValueError, make_synthetic, 10, [0, 10], ["unknown"], 1.0, 0)
    _assert_raises(ValueError, make_synthetic, 10, [0, 10], ["baseline"], -0.5, 0)

    print("PASS test_error_handling (segment, brute_force, load_signal, make_synthetic)")


# -----------------------------------------------------------------------------
# 4. Stress test: 500 random arrays (n <= 14) vs brute-force oracle
# -----------------------------------------------------------------------------
def test_stress(trials: int = 500, max_n: int = 14, seed: int = 2026) -> None:
    """Compare DP total cost against brute_force on 500 random arrays (both cost models)."""
    rng = np.random.default_rng(seed)

    for trial in range(trials):
        n = int(rng.integers(1, max_n + 1))
        K = int(rng.integers(1, min(n, 6) + 1))
        max_min_len = n // K
        min_len = int(rng.integers(1, max_min_len + 1))
        kind = COST_KINDS[trial % len(COST_KINDS)]

        # Mix several signal distributions to expose ties, constant slices, and sharp jumps
        mode = trial % 4
        if mode == 0:
            x = rng.normal(0.0, 5.0, size=n)
        elif mode == 1:
            x = rng.uniform(-10.0, 10.0, size=n)
        elif mode == 2:
            x = rng.integers(-3, 4, size=n).astype(float)
        else:
            x = np.full(n, float(rng.integers(-5, 6)))

        cost = make_cost(x, kind)
        res = segment(x, K, cost, min_len=min_len)
        bf_cost, _ = brute_force(x, K, cost, min_len=min_len)

        # Compare total_cost (not exact boundaries, because equal-cost ties are valid)
        assert abs(res.total_cost - bf_cost) <= COST_TOL, (
            f"trial {trial} mismatch (n={n}, K={K}, min_len={min_len}, kind={kind}): "
            f"dp={res.total_cost} vs bf={bf_cost}"
        )
        assert abs(res.dp[K, n] - res.total_cost) <= 1e-12
        assert len(res.boundaries) == K + 1
        assert res.boundaries[0] == 0 and res.boundaries[-1] == n
        assert all(end - start >= min_len for start, end in segments_from_boundaries(res.boundaries))

    print(f"PASS test_stress ({trials} random arrays, n <= {max_n}, sse & gauss_var)")


def main() -> None:
    test_correctness()
    test_edge_cases()
    test_error_handling()
    test_stress(trials=500, max_n=14, seed=2026)
    print("\nALL TESTS PASSED.")


if __name__ == "__main__":
    main()


# -----------------------------------------------------------------------------
# Standalone stress-test snippet (included as a comment per assignment brief)
# -----------------------------------------------------------------------------
# rng = np.random.default_rng(2026)
# for trial in range(500):
#     n = int(rng.integers(1, 15))
#     K = int(rng.integers(1, min(n, 6) + 1))
#     min_len = int(rng.integers(1, (n // K) + 1))
#     kind = ("sse", "gauss_var")[trial % 2]
#     x = rng.normal(0.0, 5.0, size=n)
#     cost = make_cost(x, kind)
#     res = segment(x, K, cost, min_len=min_len)
#     bf_cost, _ = brute_force(x, K, cost, min_len=min_len)
#     assert abs(res.total_cost - bf_cost) <= 1e-9
#     assert all(b - a >= min_len for a, b in res.segments)

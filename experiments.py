"""Experiments for the report. Owner: Person 3.

Writes CSV and PNG files to results/ for:
  1. total cost vs K (elbow)                          -> e1_elbow.csv / .png
  2. sse vs gauss_var boundary error                  -> e2_cost_models.csv / .png
  3. boundary error vs noise level                    -> e3_noise.csv / .png
  4. effect of min_len                                -> e4_min_len.csv / .png
  5. runtime vs n (confirms O(n^2))                   -> e5_runtime.csv / .png
plus results/summary.txt with one line of numbers per experiment.

Run all:       python experiments.py
Run one:       python experiments.py e3

The test signals live here (make_test_signal) so the experiments are fully controlled:
we know the TRUE boundaries, so we can measure how far the DP's cuts are from them.
The GUI reuses the same signals as its presets.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

from costs import make_cost
from dp_segmenter import segment

RESULTS = Path(__file__).resolve().parent / "results"

# ----------------------------------------------------------------------------------------
# Test signals with known true boundaries
# ----------------------------------------------------------------------------------------
SIGNAL_KINDS = ("eeg_seizure", "ecg_rate_step", "three_regime", "eeg_with_artifact", "tiny6", "tiny8")

# Suggested settings per signal: (K, cost kind, min_len). Used by the GUI presets too.
SUGGESTED = {
    "eeg_seizure": (3, "gauss_var", 5),
    "ecg_rate_step": (3, "sse", 5),
    "three_regime": (3, "sse", 1),
    "eeg_with_artifact": (3, "gauss_var", 20),
    "tiny6": (2, "sse", 1),
    "tiny8": (3, "sse", 1),
}


def make_test_signal(kind: str, noise: float = 1.0, seed: int = 0):
    """Return (x, true_boundaries) for a named test signal. Boundaries use the contract format [0, ..., n].

    noise multiplies the background noise level, so noise = 2 means twice as noisy.
      eeg_seizure       1000 samples: quiet | seizure (big 0.6 rad/sample rhythm) | quiet. Mean stays 0,
                        only the amplitude/variance changes, so this needs gauss_var.
      ecg_rate_step     300 beats of heart rate (bpm): 70 normal | 110 tachycardia | 75 recovery.
                        The level (mean) changes, so sse is the natural cost.
      three_regime      600 samples with mean levels 0, 3, -2 (generic mean-shift case).
      eeg_with_artifact eeg_seizure plus a 4-sample electrode "pop" at 150. Used for the min_len experiment.
      tiny6, tiny8      fixed hand-checkable arrays for the slides (noise and seed are ignored).
    """
    rng = np.random.default_rng(seed)
    if kind == "eeg_seizure" or kind == "eeg_with_artifact":
        b = [0, 400, 600, 1000]
        x = rng.normal(0.0, 1.0 * noise, b[-1])
        t = np.arange(b[2] - b[1])
        x[b[1]:b[2]] += 4.0 * np.sin(0.6 * t)
        if kind == "eeg_with_artifact":
            x[150:154] += 15.0
        return x, b
    if kind == "ecg_rate_step":
        b = [0, 120, 220, 300]
        levels = [70.0, 110.0, 75.0]
        x = np.concatenate([np.full(b[k + 1] - b[k], levels[k]) for k in range(3)])
        return x + rng.normal(0.0, 4.0 * noise, b[-1]), b
    if kind == "three_regime":
        b = [0, 200, 400, 600]
        levels = [0.0, 3.0, -2.0]
        x = np.concatenate([np.full(b[k + 1] - b[k], levels[k]) for k in range(3)])
        return x + rng.normal(0.0, 1.0 * noise, b[-1]), b
    if kind == "tiny6":
        return np.array([1.0, 1, 2, 9, 10, 9]), [0, 3, 6]
    if kind == "tiny8":
        return np.array([2.0, 2, 3, 8, 9, 8, 1, 2]), [0, 3, 6, 8]
    raise ValueError(f"unknown signal kind {kind!r}; choose one of {SIGNAL_KINDS}")


def boundary_error(found: list[int], true: list[int]) -> float:
    """Mean distance (in samples) from each TRUE change point to the nearest FOUND change point.

    Change points are the interior boundaries (without 0 and n). 0 means every true change was hit exactly.
    """
    found_cp, true_cp = np.array(found[1:-1]), np.array(true[1:-1])
    if true_cp.size == 0:
        return 0.0
    if found_cp.size == 0:
        return float("inf")
    return float(np.mean([np.min(np.abs(found_cp - t)) for t in true_cp]))


def run(x, K, kind, min_len):
    """Segment x with the given cost and return the SegmentationResult."""
    return segment(x, K, make_cost(x, kind), min_len=min_len)


# ----------------------------------------------------------------------------------------
# Small output helpers
# ----------------------------------------------------------------------------------------
def _write_csv(name: str, header: list[str], rows: list[list]) -> None:
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _new_figure(ncols: int = 1):
    import matplotlib
    matplotlib.use("Agg")                      # write files, never open a window
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, ncols, figsize=(6.4 * ncols if ncols > 1 else 6.4, 3.8), dpi=150)
    return plt, fig, axes


def _save(plt, fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(RESULTS / name)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# E1: total cost vs K (elbow)
# ----------------------------------------------------------------------------------------
def e1_elbow(k_max: int = 8) -> str:
    """One DP run with K = k_max gives dp[k][n] for EVERY k <= k_max (the rows do not depend on K)."""
    plt, fig, axes = _new_figure(2)
    rows, notes = [], []
    for ax, sig in zip(axes, ("eeg_seizure", "ecg_rate_step")):
        _, kind, L = SUGGESTED[sig]
        x, true_b = make_test_signal(sig)
        res = run(x, k_max, kind, L)
        costs = [float(res.dp[k, res.n]) for k in range(1, k_max + 1)]
        for k, c in enumerate(costs, start=1):
            rows.append([sig, kind, k, c])
        # drop[k] = how much adding the k-th segment reduced the cost
        drops = [costs[k - 1] - costs[k] for k in range(1, k_max)]
        ax.plot(range(1, k_max + 1), costs, "o-")
        ax.axvline(len(true_b) - 1, ls="--", color="gray", label=f"true K = {len(true_b) - 1}")
        ax.set(title=f"{sig} ({kind})", xlabel="number of segments K", ylabel="total cost dp[K][n]")
        ax.legend()
        notes.append(f"{sig}: cost drop K1->2 {drops[0]:.1f}, K2->3 {drops[1]:.1f}, K3->4 {drops[2]:.1f}")
    _write_csv("e1_elbow.csv", ["signal", "cost", "K", "total_cost"], rows)
    _save(plt, fig, "e1_elbow.png")
    return "E1 elbow: " + "; ".join(notes)


# ----------------------------------------------------------------------------------------
# E2: sse vs gauss_var
# ----------------------------------------------------------------------------------------
def e2_cost_models(seeds: int = 10) -> str:
    rows, means = [], {}
    for sig in ("eeg_seizure", "ecg_rate_step"):
        K, _, L = SUGGESTED[sig]
        for kind in ("sse", "gauss_var"):
            errs = []
            for s in range(seeds):
                x, true_b = make_test_signal(sig, seed=s)
                errs.append(boundary_error(run(x, K, kind, L).boundaries, true_b))
            means[(sig, kind)] = float(np.mean(errs))
            rows.append([sig, kind, means[(sig, kind)], float(np.max(errs))])
    _write_csv("e2_cost_models.csv", ["signal", "cost", "mean_boundary_error", "max_boundary_error"], rows)

    plt, fig, ax = _new_figure()
    sigs = ["eeg_seizure", "ecg_rate_step"]
    pos = np.arange(len(sigs))
    for off, kind in ((-0.2, "sse"), (0.2, "gauss_var")):
        vals = [means[(s, kind)] for s in sigs]
        bars = ax.bar(pos + off, vals, width=0.4, label=kind)
        ax.bar_label(bars, fmt="%.1f")
    ax.set_xticks(pos, sigs)
    ax.set(ylabel=f"mean boundary error (samples, {seeds} seeds)", title="Which cost finds the true changes?")
    ax.legend()
    _save(plt, fig, "e2_cost_models.png")
    return "E2 cost models (mean boundary error): " + ", ".join(f"{s}/{k} {v:.1f}" for (s, k), v in means.items())


# ----------------------------------------------------------------------------------------
# E3: boundary error vs noise
# ----------------------------------------------------------------------------------------
NOISE_LEVELS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def e3_noise(seeds: int = 10) -> str:
    rows, curves = [], {}
    for sig in ("eeg_seizure", "ecg_rate_step"):
        K, kind, L = SUGGESTED[sig]
        curve = []
        for lvl in NOISE_LEVELS:
            errs = []
            for s in range(seeds):
                x, true_b = make_test_signal(sig, noise=lvl, seed=s)
                errs.append(boundary_error(run(x, K, kind, L).boundaries, true_b))
            curve.append(float(np.mean(errs)))
            rows.append([sig, kind, lvl, curve[-1]])
        curves[sig] = (kind, curve)
    _write_csv("e3_noise.csv", ["signal", "cost", "noise_multiplier", "mean_boundary_error"], rows)

    plt, fig, ax = _new_figure()
    for sig, (kind, curve) in curves.items():
        ax.plot(NOISE_LEVELS, curve, "o-", label=f"{sig} ({kind})")
    ax.set(xlabel="noise multiplier (1 = default)", ylabel="mean boundary error (samples)",
           title="Accuracy as the signal gets noisier")
    ax.legend()
    _save(plt, fig, "e3_noise.png")
    return "E3 noise: " + "; ".join(
        f"{s}: " + ", ".join(f"x{l}->{e:.1f}" for l, e in zip(NOISE_LEVELS, c)) for s, (_, c) in curves.items()
    )


# ----------------------------------------------------------------------------------------
# E4: effect of min_len
# ----------------------------------------------------------------------------------------
MIN_LENS = (1, 5, 10, 20, 50)

# min_len does not decide WHETHER the seizure is found; it decides how SHORT a segment may be.
# Scenarios (signal, K, cost):
#   too_many_K : eeg_seizure with K = 6 although the truth has 3 segments. The 3 extra segments must go
#                somewhere; with min_len = 1 they become junk 4-5 sample slivers.
#   artifact   : eeg_with_artifact with K = 5. With a small min_len the DP can cut the 4-sample
#                electrode spike out as its own segment (useful: it isolates the artifact).
#   artifact_K3: eeg_with_artifact with K = 3 (the true number). The spike "steals" a cut whatever
#                min_len is: a limitation for the report (fix: allow one more segment, not min_len).
E4_SCENARIOS = {
    "too_many_K": ("eeg_seizure", 6, "gauss_var"),
    "artifact": ("eeg_with_artifact", 5, "gauss_var"),
    "artifact_K3": ("eeg_with_artifact", 3, "gauss_var"),
}


def e4_min_len() -> str:
    rows, shortest, timeline = [], {}, {}
    for name, (sig, K, kind) in E4_SCENARIOS.items():
        x, true_b = make_test_signal(sig)
        shortest[name] = []
        for L in MIN_LENS:
            res = run(x, K, kind, L)
            seg_lens = [b - a for a, b in res.segments]
            shortest[name].append(min(seg_lens))
            rows.append([name, sig, K, L, boundary_error(res.boundaries, true_b), min(seg_lens),
                         " ".join(map(str, res.boundaries))])
            if name == "too_many_K":
                timeline[L] = res.boundaries
    _write_csv("e4_min_len.csv",
               ["scenario", "signal", "K", "min_len", "boundary_error", "shortest_segment", "boundaries"], rows)

    plt, fig, axes = _new_figure(2)
    for name in ("too_many_K", "artifact"):
        axes[0].plot([str(L) for L in MIN_LENS], shortest[name], "o-", label=name)
    axes[0].set(xlabel="min_len", ylabel="shortest segment found (samples)", title="min_len sets the shortest segment")
    axes[0].legend()
    # Timeline: one row per min_len, coloured spans = the segments found (too_many_K scenario).
    for r, L in enumerate(MIN_LENS):
        b = timeline[L]
        for k in range(len(b) - 1):
            axes[1].barh(r, b[k + 1] - b[k], left=b[k], color=f"C{k % 10}", edgecolor="black", lw=0.5)
    for t in (400, 600):
        axes[1].axvline(t, ls="--", color="black", lw=1)
    axes[1].set_yticks(range(len(MIN_LENS)), [f"min_len={L}" for L in MIN_LENS])
    axes[1].set(xlabel="sample (dashed = true seizure start/end)", title="eeg_seizure, K = 6 (true K = 3)")
    _save(plt, fig, "e4_min_len.png")
    return "E4 min_len: " + "; ".join(f"{r[0]} L={r[3]} -> {r[6]}" for r in rows)


# ----------------------------------------------------------------------------------------
# E5: runtime vs n
# ----------------------------------------------------------------------------------------
class _CountingCost:
    """Wraps a cost model, hides cost_many (forces the plain loop) and counts cost() calls."""

    def __init__(self, inner) -> None:
        self.inner, self.calls = inner, 0

    def cost(self, i: int, j: int) -> float:
        self.calls += 1
        return self.inner.cost(i, j)


SCALAR_NS = (100, 200, 300, 400, 600, 800)
VECTOR_NS = (250, 500, 1000, 2000, 4000)


def e5_runtime(K: int = 3) -> str:
    rng = np.random.default_rng(0)
    rows, scalar_t, calls, vector_t = [], [], [], []
    for n in SCALAR_NS:
        x = rng.normal(size=n)
        c = _CountingCost(make_cost(x, "sse"))
        t0 = time.perf_counter()
        segment(x, K, c)
        scalar_t.append(time.perf_counter() - t0)
        calls.append(c.calls)
        rows.append(["scalar", n, scalar_t[-1], c.calls])
    for n in VECTOR_NS:
        x = rng.normal(size=n)
        t0 = time.perf_counter()
        segment(x, K, make_cost(x, "sse"))
        vector_t.append(time.perf_counter() - t0)
        rows.append(["vectorized", n, vector_t[-1], ""])
    _write_csv("e5_runtime.csv", ["engine_path", "n", "seconds", "cost_calls"], rows)

    # Slope of log(time) vs log(n): about 2 means time grows like n^2.
    slope_t = float(np.polyfit(np.log(SCALAR_NS), np.log(scalar_t), 1)[0])
    slope_c = float(np.polyfit(np.log(SCALAR_NS), np.log(calls), 1)[0])

    plt, fig, axes = _new_figure(2)
    axes[0].loglog(SCALAR_NS, scalar_t, "o-", label=f"plain loop (slope {slope_t:.2f})")
    axes[0].loglog(VECTOR_NS, vector_t, "s-", label="vectorized cost_many")
    ref = np.array(SCALAR_NS, float)
    axes[0].loglog(ref, scalar_t[0] * (ref / ref[0]) ** 2, "k--", lw=1, label="n^2 reference")
    axes[0].set(xlabel="n (samples)", ylabel="seconds", title=f"Runtime, K = {K}")
    axes[0].legend(fontsize=8)
    axes[1].plot(SCALAR_NS, calls, "o-", label="measured cost() calls")
    ns = np.array(SCALAR_NS)
    axes[1].plot(ns, (K - 1) * ns ** 2 / 2, "k--", lw=1, label="(K-1) n^2 / 2  (row k=1 only tries i=0)")
    axes[1].set(xlabel="n (samples)", ylabel="cost evaluations", title=f"Work done, K = {K}")
    axes[1].legend(fontsize=8)
    _save(plt, fig, "e5_runtime.png")
    return (f"E5 runtime: log-log slope time {slope_t:.2f}, cost calls {slope_c:.2f} (2 = quadratic); "
            f"n={SCALAR_NS[-1]}: {scalar_t[-1]:.2f}s plain, {calls[-1]} calls; "
            f"vectorized n={VECTOR_NS[-1]}: {vector_t[-1]:.2f}s")


EXPERIMENTS = {"e1": e1_elbow, "e2": e2_cost_models, "e3": e3_noise, "e4": e4_min_len, "e5": e5_runtime}


def main(which: list[str] | None = None) -> None:
    RESULTS.mkdir(exist_ok=True)
    names = which or list(EXPERIMENTS)
    unknown = [w for w in names if w not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"unknown experiment(s) {unknown}; choose from {list(EXPERIMENTS)}")
    lines = []
    for name in names:
        t0 = time.perf_counter()
        line = EXPERIMENTS[name]()
        print(f"{line}   [{time.perf_counter() - t0:.1f}s]")
        lines.append(line)
    if which is None:
        (RESULTS / "summary.txt").write_text("\n".join(lines) + "\n")
    print(f"Outputs written to {RESULTS}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)

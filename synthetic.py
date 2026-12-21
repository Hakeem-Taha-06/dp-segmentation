"""Synthetic signals with known boundaries. Owner: Person 1."""
import numpy as np
from common import segments_from_boundaries

def make_synthetic(n, boundaries, regimes, noise, seed):
    """Build a signal from regimes (e.g. quiet baseline, high-amplitude burst as the "seizure").

    regimes: one name per segment: "baseline" (0), "seizure" (big sine wave), "high" (3) or "low" (-2).
    Return (x, true_boundaries). The same seed always gives the same signal.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be a finite number >= 0")

    boundaries = [int(b) for b in boundaries]
    if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != n:
        raise ValueError("boundaries must start at 0, end at n, and have at least 2 entries")
    if any(boundaries[k] >= boundaries[k + 1] for k in range(len(boundaries) - 1)):
        raise ValueError("boundaries must be strictly increasing")
    if len(regimes) != len(boundaries) - 1:
        raise ValueError("len(regimes) must equal len(boundaries) - 1")


    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=float)

    for (start, end), regime in zip(segments_from_boundaries(boundaries), regimes):
        length = end - start
        t = np.arange(length)

        if regime == "baseline":
            base = np.zeros(length, dtype=float)
        elif regime == "seizure":
            base = 4.0 * np.sin(0.6 * t)
        elif regime == "high":
            base = np.full(length, 3.0, dtype=float)
        elif regime == "low":
            base = np.full(length, -2.0, dtype=float)
        else:
            raise ValueError(f"unknown regime: {regime!r}")

        x[start:end] = base + rng.normal(0.0, noise, size=length)
    return x, boundaries
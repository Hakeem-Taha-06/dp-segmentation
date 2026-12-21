"""Command line for the project.

    python main.py --demo                          run every test signal with its suggested settings
    python main.py --signal tiny8 --K 3            one test signal; prints the dp table and backtracking
    python main.py --file my.csv --K 3 --cost gauss_var --min_len 5
    python main.py --gui                           open the window
"""
from __future__ import annotations

import argparse
import sys

from costs import COST_KINDS, make_cost
from data_loader import load_signal
from dp_segmenter import format_table, format_trace, segment
from experiments import SIGNAL_KINDS, SUGGESTED, boundary_error, make_test_signal


def show(x, K, kind, min_len, true_boundaries=None) -> None:
    """Segment x and print the result. The dp table is printed only for short signals."""
    result = segment(x, K, make_cost(x, kind), min_len)
    print(f"n = {x.size}, K = {K}, cost = {kind}, min_len = {min_len}")
    print(f"total cost {result.total_cost:.6g}, boundaries {result.boundaries}")
    if true_boundaries is not None:
        print(f"true boundaries {true_boundaries}, "
              f"mean error {boundary_error(result.boundaries, true_boundaries):.1f} samples")
    if x.size <= 20:
        print("\nDP table (* = on the backtracking path)")
        print(format_table(result))
    print()
    print(format_trace(result))


def main() -> int:
    parser = argparse.ArgumentParser(description="Optimal EEG/ECG segmentation with dynamic programming")
    parser.add_argument("--demo", action="store_true", help="run every test signal")
    parser.add_argument("--gui", action="store_true", help="open the window")
    parser.add_argument("--signal", choices=SIGNAL_KINDS, help="a built-in test signal")
    parser.add_argument("--file", help="a one-column CSV file")
    parser.add_argument("--K", type=int, help="number of segments")
    parser.add_argument("--cost", choices=COST_KINDS, help="sse (level) or gauss_var (spread)")
    parser.add_argument("--min_len", type=int, help="shortest allowed segment")
    args = parser.parse_args()

    if args.gui:
        from gui import launch
        launch()
        return 0
    if args.demo:
        for name in SIGNAL_KINDS:
            K, kind, min_len = SUGGESTED[name]
            x, true_b = make_test_signal(name)
            result = segment(x, K, make_cost(x, kind), min_len)
            print(f"{name:18} K={K} {kind:9} min_len={min_len:<3} boundaries {result.boundaries}  "
                  f"true {true_b}  cost {result.total_cost:.4g}")
        return 0

    try:
        if args.file:
            x, true_b = load_signal(args.file), None
            K, kind, min_len = 3, "sse", 1
        else:
            name = args.signal or "tiny8"
            x, true_b = make_test_signal(name)
            K, kind, min_len = SUGGESTED[name]
        # A value typed on the command line wins over the suggested one (even a wrong one, like K = 0).
        K = args.K if args.K is not None else K
        min_len = args.min_len if args.min_len is not None else min_len
        show(x, K, args.cost or kind, min_len, true_b)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

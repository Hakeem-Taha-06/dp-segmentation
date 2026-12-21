# Optimal EEG/ECG segmentation with dynamic programming

Cut a signal x[0..n-1] into exactly K consecutive pieces (for example "normal" and "seizure")
so that the total cost of the pieces is as low as possible. A piece is cheap when it looks
like one steady behaviour and expensive when it mixes two.

Dynamic programming finds the best answer in O(K·n²) time instead of trying all
C(n-1, K-1) ways to cut:

    dp[k][j] = lowest cost to cut the first j samples into k pieces
    dp[k][j] = min over i of  dp[k-1][i] + cost(i, j)

The answer is dp[K][n]. Following the saved choices (parent pointers) back from dp[K][n]
gives the cuts.

## Files

| File | Owner | What it does |
| --- | --- | --- |
| `common.py` | Person 2 | Shared contract: `SegmentationResult`, `CostModel` |
| `dp_segmenter.py` | Person 2 | DP engine: `segment()`, backtracking, `format_trace()`, `format_table()` |
| `costs.py` | Person 3 | Segment costs in O(1) with prefix sums: `sse` (level), `gauss_var` (spread) |
| `experiments.py` | Person 3 | Five experiments (E1–E5); writes CSV and PNG files to `results/` |
| `data_loader.py` | Person 1 | `load_signal()` for one-column CSV files, `downsample()` for long signals |
| `synthetic.py` | Person 1 | `make_synthetic()`: test signals with known change points |
| `brute_force.py` | Person 1 | Tries every split; the slow but obviously correct answer for testing |
| `tests.py` | Person 1 | Correctness, edge cases, bad input, and 500 random signals against brute force |
| `plotting.py`, `gui.py` | Person 4 | All pictures, and the window |
| `main.py`, `README.md`, `report/`, `slides/` | Person 5 | Command line, documentation, presentation |

More detail for each part is in `report/`.

## Contract (summary)

* 0-based indexing; a segment is the half-open slice `x[a:b]` (sample `b` is not included).
* `boundaries` has K+1 strictly increasing ints: `[0, b1, ..., n]`.
* `dp` and `parent` have shape `(K+1, n+1)`; impossible `dp` cells are `inf`, unused `parent` cells are -1.
* `segment(x, K, cost, min_len=1) -> SegmentationResult`
* `make_cost(x, kind="sse") -> CostModel` with `cost(i, j)` in O(1)
* Bad input raises `ValueError`.

## Setup

Tested with Python 3.11, numpy 2.4 and matplotlib 3.11.

```
pip install -r requirements.txt
```

## Run

Every command below was run and works.

```
python tests.py                                   # all tests; prints ALL TESTS PASSED
python main.py --demo                             # every test signal with its suggested settings
python main.py --signal tiny8 --K 3               # one signal: dp table and backtracking steps
python main.py --file my.csv --K 3 --cost gauss_var --min_len 5
python main.py --gui                              # the window (same as: python gui.py)
python experiments.py                             # the five experiments, results in results/
python costs.py                                   # self-check of the cost formulas
python plotting.py                                # writes results/plot_demo.png
```

A signal file is one number per line. Files longer than 2000 samples are shortened by the GUI.

## Team workflow

One branch per person, merged into `main`. Edit only your own files.

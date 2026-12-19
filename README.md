# Optimal EEG/ECG segmentation with dynamic programming

Split a signal x[0..n-1] into the best K consecutive segments (for example seizure and
non-seizure) by minimising the total segment cost with dynamic programming.

## Layout

| File | Owner | Purpose |
| --- | --- | --- |
| `common.py` | Person 2 | Shared contract: `SegmentationResult`, `CostModel` |
| `dp_segmenter.py` | Person 2 | DP engine: `segment()`, `format_trace()` (currently a stub) |
| `costs.py` | Person 3 | `make_cost(x, kind)`: `sse`, `gauss_var` |
| `experiments.py` | Person 3 | Experiments writing to `results/` |
| `data_loader.py` | Person 1 | `load_signal()`, `downsample()` |
| `synthetic.py` | Person 1 | `make_synthetic()` with known boundaries |
| `brute_force.py` | Person 1 | Oracle for testing |
| `tests.py` | Person 1 | Correctness, edge-case and stress tests |
| `plotting.py`, `gui.py` | Person 4 | Visualization and GUI |
| `main.py`, `README.md`, `report/`, `slides/` | Person 5 | CLI, documentation, delivery |
| `data/`, `results/` | Persons 1 and 3 | Input signals, experiment outputs |

## Contract (summary)

* 0-based indexing; a segment is the half-open slice `x[a:b]`.
* `boundaries` has K+1 strictly increasing ints: `[0, b1, ..., n]`.
* `dp` and `parent` have shape `(K+1, n+1)`; infeasible `dp` cells are `inf`, undefined `parent` cells are -1.
* `segment(x, K, cost, min_len=1) -> SegmentationResult`
* `make_cost(x, kind="sse") -> CostModel` with `cost(i, j)` in O(1)
* Bad input raises `ValueError`.

See `common.py` for the exact types. Tell everyone before changing the contract.

## Setup

```
pip install -r requirements.txt
```

## Run

To be completed by Person 5 once the modules are merged:

```
python main.py --demo
python main.py --gui
python tests.py
python experiments.py
```

## Team workflow

One branch per person (`data-tests`, `engine`, `costs`, `gui`, `docs`), merged into `main`
at the checkpoints in the plan. Edit only your own files.

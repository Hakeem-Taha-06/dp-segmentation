# dp_segmenter.py: details, decisions and worked example

Owner: Person 2. The code keeps short docstrings; everything longer lives here.

## 1. Decisions taken

| # | Question | Decision | Why |
| --- | --- | --- | --- |
| 1 | Inner loop | Scalar loop over `cost.cost(i, j)`, with an automatic fast path when the cost model also has `cost_many` (`VectorCostModel`) | Works with Person 3's first version and becomes faster if they add `cost_many`. Measured: n = 1000, K = 5 takes about 1.2 s scalar and 0.04 s vectorized |
| 2 | Validation | `ValueError` for: empty or non-1-D signal, NaN or inf, non-numeric data, K or `min_len` not an integer, K < 1, `min_len` < 1, K > n, K * `min_len` > n. Lists are accepted and converted to a float array | Every failure has a clear message; matches the contract in `common.py` |
| 3 | Ties | The smallest `i` wins (strict `<` in the loop, `np.argmin` in the vector path) | Deterministic. Tests compare total cost, not exact boundaries |
| 4 | Printing | `format_trace(result)` and `format_table(result, max_n=20)` | The brief asks for the DP table and printed backtracking steps |
| 5 | Progress callback | None. Signature stays `segment(x, K, cost, min_len=1)` | Not needed; runs are short |
| 6 | Comments | Short docstrings in the code, heavy detail in this file | As requested |

Extra decisions made while writing the code:

- A `cost` object without a `cost()` method raises `TypeError` (a programming error, not bad data).
- The engine cannot check that the cost model was built from the same signal `x`. Whoever calls `segment()` is responsible for that.
- A cost model that returns NaN or inf raises `ValueError` naming the cell, instead of producing a silent wrong answer.
- The dp table is filled for every `j` from `k * min_len` to `n`, as in the plan doc. Cells that cannot lead to `dp[K][n]` are still computed, which keeps the table the standard one for slides and the GUI heatmap.
- Row k = 1 only tries `i = 0`, because `dp[0][i]` is inf for every `i > 0`.

## 2. Recurrence

With L = `min_len`:

```
dp[0][0] = 0,  dp[0][j] = inf  (j > 0)
dp[k][j] = min over i in [(k-1)L, j-L] of dp[k-1][i] + cost(i, j)
parent[k][j] = the i that gives the minimum (smallest on ties)
answer = dp[K][n]
```

`dp[k][j]` is the cheapest way to cut the first j samples into exactly k segments. The last segment is `x[i:j]`; whatever comes before it must itself be an optimal (k-1)-split of `x[:i]`.

The lower bound `(k-1)L` on i exists because k-1 segments of at least L samples need that many samples. The upper bound `j-L` leaves room for the last segment.

## 3. How the code is organised

1. `_validate`: checks the inputs, returns a float array.
2. `_fill_tables`: row by row (k = 1..K), column by column (j), picks the best i, stores `dp` and `parent`.
3. `_backtrack`: starts at (K, n), reads `parent`, collects `(k, j, i)` steps and the boundaries.
4. `segment`: runs the three steps and builds the `SegmentationResult` (which re-checks its own consistency).
5. `format_trace`, `format_table`: text output only; they never change the result.

## 4. Worked example (n = 6, K = 2, SSE cost)

Signal: `x = [1, 1, 2, 9, 10, 9]`. The jump from 2 to 9 is the obvious cut.

Cells on the backtrack path end with `*`:

```
     j      0      1      2      3      4      5      6
   k=0     0*    inf    inf    inf    inf    inf    inf
   k=1    inf      0      0 0.667*   44.8   81.2   97.3
   k=2    inf    inf      0      0  0.667   1.17  1.33*
```

Hand check of the last cell, `dp[2][6]`, which tries i = 1..5:

- i = 3: `dp[1][3] + SSE(x[3:6])` = 0.667 + 0.667 = 1.33, the minimum.
- i = 5: `dp[1][5] + SSE(x[5:6])` = 81.2 + 0 = 81.2, far worse because segment 1 would swallow the jump.

Backtracking:

```
Backtracking from dp[2][6] = 1.33333
Step 1: k=2, j=6 -> segment x[3:6] (3 samples), cost 0.666667, from dp[1][3]
Step 2: k=1, j=3 -> segment x[0:3] (3 samples), cost 0.666667, from dp[0][0]
Boundaries: [0, 3, 6]
```

With K = 3 on the same signal the engine returns `[0, 2, 3, 6]` with total cost 0.667: the cheapest extra cut isolates the single sample 2.

## 5. Edge cases

| Input | Behaviour |
| --- | --- |
| K = 1 | One segment, boundaries `[0, n]`, cost = `cost(0, n)` |
| K = n | Every sample is its own segment (when `min_len` = 1) |
| n = 1, K = 1 | Boundaries `[0, 1]`, cost = `cost(0, 1)` |
| Constant signal | Many equally good splits. The tie rule gives the earliest cuts, for example `[0, 1, 2, 8]` for n = 8, K = 3 |
| K * `min_len` > n | `ValueError` before any work is done |
| NaN or inf in the signal | `ValueError` |
| Cost model returns NaN or inf | `ValueError` naming the dp cell |

## 6. Notes for the other people

Person 1 (tests):
- Compare `total_cost` with the brute-force cost within about 1e-9. Do not require identical boundaries; equal-cost splits are common on synthetic data and constant signals.
- Cases worth including: every row of the edge-case table above, plus the n = 6 example in section 4 with its exact boundaries `[0, 3, 6]`.

Person 3 (costs):
- `cost(i, j)` is called with 0 <= i < j <= n only, and must return a finite float.
- `cost_many(i, j)` receives an int array of ascending start points, all less than j, and returns a float array of the same length. If it is present the engine uses it automatically. Rounding differences between `cost` and `cost_many` can change which of two nearly equal splits wins, but not the total cost beyond rounding.

Person 4 (GUI):
- `result.dp` has `inf` in cells that are impossible, so mask them in the heatmap.
- `result.trace` is in backtracking order (k = K first). Step number s in the stepper is `trace[s]`.

Person 5 (report and CLI):
- Time is O(K n^2) cost evaluations, space is O(K n) for `dp` and `parent` plus whatever the cost model stores (O(n) for prefix sums).
- Correctness argument: see section 2, last sentence; the cut-and-paste argument is in the plan doc.
- `format_table` refuses n > 20 by default; pass a larger `max_n` only for a quick look.

## 7. Verification already done

- 347 random cases (n up to 11, K up to n, `min_len` 1 to 3): total cost equals brute force, scalar and vectorized paths agree, every segment respects `min_len`.
- All the invalid inputs in section 1 raise the intended errors.
- n = 1000, K = 5 with a variance burst in the middle: scalar 1.2 s, vectorized 0.04 s.

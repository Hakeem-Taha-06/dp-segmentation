# brute_force.py and tests.py: how we know the DP is correct

These notes cover Person 1's part: the brute-force check, the tests, and the two helpers
(`data_loader.py`, `synthetic.py`).

## 1. The idea in one sentence

Brute force tries **every** way to cut the signal, so its answer is obviously the best one.
If the DP always finds the same lowest cost, the DP is correct.

## 2. Brute force (`brute_force.py`)

1. Choose K−1 cut positions out of 1, 2, …, n−1 (`itertools.combinations`).
2. Add 0 at the start and n at the end: `[0, cut1, …, n]`.
3. Skip the split if any piece is shorter than `min_len`.
4. Add up `cost(start, end)` for every piece.
5. Keep the cheapest split.

It never calls the DP. It refuses signals longer than 20 samples, because the number of
splits grows too fast.

**Example:** `2 2 3 8 9 8 1 2` with K = 3 has C(7, 2) = 21 splits. Brute force tries all 21.
The cheapest is `[0, 3, 6, 8]` with cost 0.667 + 0.667 + 0.5 = 1.83, the same as the DP.

## 3. Why the DP is correct (the proof in words)

Take the best way to cut the first j samples into k pieces, and look at its last piece
`x[i:j]`. Everything before it is a cut of the first i samples into k−1 pieces.

That earlier part must itself be the best possible cut of the first i samples. If it were
not, we could swap in a cheaper one and get a cheaper total, which is impossible because we
started from the best.

So the best total is "best cut of the first i samples into k−1 pieces" plus "cost of the
last piece", for the best choice of i:

    dp[k][j] = min over i of  dp[k-1][i] + cost(i, j)

The DP tries every allowed i, so it cannot miss the best one. Row k uses only row k−1, and
row 0 is known (`dp[0][0] = 0`, everything else in row 0 is impossible). Filling the rows in
order therefore gives the right value in every cell, and `dp[K][n]` is the answer.

## 4. Cost of each method

| Method | Work | n = 14, K = 6 | n = 1000, K = 6 |
| --- | --- | --- | --- |
| Brute force | C(n−1, K−1) splits × K costs | 1,287 splits | about 8 × 10¹² splits: impossible |
| DP | about (K−1)·n²/2 cost calls | about 500 | about 2.5 million: under a second |

This is why brute force is used only to **check** the DP on small signals.

## 5. What `tests.py` checks

Run `python tests.py`. It has four groups and stops at the first failure with exit status 1.

| Group | What | Examples |
| --- | --- | --- |
| 1. Correctness | answers checked by hand, and synthetic signals | tiny6 → [0,3,6], cost 4/3; tiny8 → [0,3,6,8], cost 11/6; [1,1,5,5] → [0,2,4], cost 0; seizure and level changes found within 5–10 samples |
| 2. Edge cases | unusual but valid input | K = 1, K = n, n = 1, constant signal (many equal answers), a `min_len` that changes the answer, file loading, downsampling, same seed gives same signal |
| 3. Bad input | must raise a clear error | empty, NaN, inf, 2-D, text, K = 0, K > n, K = 2.5, K = True, K·min_len > n, wrong cost object, bad files |
| 4. Stress | 500 random signals, n ≤ 14, both costs | DP cost = brute-force cost |

For every DP result, `check_result` checks:
- the boundaries start at 0, end at n, have K+1 entries, and every piece has at least `min_len` samples;
- the total equals the sum of the piece costs, and equals `dp[K][n]`;
- every backtracking step follows a parent pointer and satisfies the formula above;
- the total equals the brute-force total.

When two splits cost exactly the same (a tie), the DP and brute force may pick different ones.
That is fine, so only the **cost** is compared, not the cuts.

The random signals use a fixed seed (2026), so a failure can be repeated exactly. The failure
message prints the trial number, n, K, `min_len`, the cost and the signal itself.

**Does it really catch bugs?** Yes. Adding 5 to the cost of every 2-sample piece makes the
tests fail at once, on tiny8 (cost 6.83 instead of 1.83) and on random trial 2.

## 6. Result

```
PASS 1 correctness: 3 hand-checked signals, 3 synthetic signals
PASS 2 edge cases: K=1, K=n, n=1, ties, binding min_len, loader, downsample, synthetic
PASS 3 bad input: every invalid input raises a clear error
PASS 4 stress: 500 random signals (n <= 14, sse and gauss_var) match brute force

ALL TESTS PASSED
```

It takes about 4 seconds.

## 7. The helpers

- `load_signal(path)` reads a one-column CSV. Empty files, text, NaN, inf and two columns raise `ValueError`.
- `downsample(x, max_n)` shortens a long signal to at most `max_n` samples by averaging blocks. The GUI uses it for files longer than 2000 samples.
- `make_synthetic(n, boundaries, regimes, noise, seed)` builds a test signal piece by piece:
  "baseline" = 0, "seizure" = a big sine wave, "high" = 3, "low" = −2, plus noise.

## 8. Limits

- Brute force only checks signals up to n = 14 in the tests (20 at most). Larger signals are
  checked by the proof, and by the synthetic signals whose true cuts are known.
- The tests check that the DP is optimal for the **cost it is given**. Whether that cost fits
  the real signal is a different question, answered by experiment E2 (`sse` misses the seizure,
  `gauss_var` finds it).

## 9. What to say in the discussion (about 30 seconds)

"To prove the DP is correct we wrote a brute force that tries every possible split. It is far
too slow for real signals, but for small ones it is obviously right. We ran both on 500 random
signals with both costs and different K and min_len values, and the costs always matched. We
also check the hand-solved examples, the edge cases like K = 1 and K = n, and that bad input
gives a clear error. On top of the tests there is the proof: the best split always ends with a
best split of what comes before the last piece, which is exactly what the formula uses."

# costs.py and experiments.py: notes, decisions and results

These notes explain what Part 3 does, why each choice was made, what the experiments
found, what goes on the slides, and what the TA may ask.

---

## 0. The whole project in four lines (so this file makes sense alone)

- A signal is a list of numbers, e.g. `x = [1, 1, 2, 9, 10, 9]`.
- We cut it into **K pieces** so that each piece is "steady" (one regime: normal, seizure, ...).
- Every piece gets a **cost** = how badly it fits "one steady regime". The best split has the **smallest total cost**.
- Hakeem's DP engine (`dp_segmenter.py`) finds that best split. **Part 3 supplies the cost** and then **tests how well the whole method works**.

```
signal x  ──►  costs.py: cost(i, j) = "how messy is x[i:j]?"  ──►  dp_segmenter.segment()  ──►  boundaries
                                                                          │
                                       experiments.py: "how well does this work when we change things?"
```

---

## 1. Files and how to run

| File | What it does | Run |
| --- | --- | --- |
| `costs.py` | `make_cost(x, kind)` returns a cost model with `cost(i, j)` (and `cost_many`) in O(1) | `python costs.py` runs a self-check |
| `experiments.py` | Test signals with known answers, the error metric, 5 experiments | `python experiments.py` (all) or `python experiments.py e3` (one) |
| `results/` | `e1 … e5` CSV + PNG files and `summary.txt` (one line of numbers per experiment) | written by `experiments.py`, about 10 s |

---

## 2. What a cost is

**Question a cost answers:** "If `x[i:j]` were ONE segment, how bad would that be?"

- Small cost → the values agree with each other → probably one regime.
- Big cost → the slice mixes two regimes → there should be a cut inside it.

Slices are half-open like everywhere in the project: `x[i:j]` = positions i, i+1, …, j−1, so it has `j − i` samples.

### 2.1 SSE (sum of squared errors), kind = "sse": finds a change in the LEVEL (mean)

SSE = take the slice's average, measure each value's distance from it, square, add up.

Example `x[0:3] = [1, 1, 2]`: mean = 4/3, distances −1/3, −1/3, +2/3, squares 1/9 + 1/9 + 4/9 = **0.667** (steady).
`x[0:4] = [1, 1, 2, 9]`: mean = 3.25, SSE = **44.75** (the 9 does not belong).

### 2.2 GaussVar, kind = "gauss_var": finds a change in the SHAKING (variance)

```
GaussVar(i, j) = (j − i) · ln( SSE(i, j) / (j − i)  +  eps )
                  length       variance of the slice
```

Why SSE is not enough for EEG: a seizure is still centred on 0, it just swings much harder.

```
[0, 0, 0, 0,  −5, 5, −5, 5]        both halves have mean 0
```

SSE of the whole thing is 100, and split into the two halves it is 0 + 100 = 100. **Cutting does not lower the SSE**, so SSE cannot see this change. GaussVar works with the *variance* of each piece:
the quiet half has variance ≈ 0, the loud half 25; keeping them together gives variance 12.5 over 8 samples.
Splitting lowers the total, so the DP cuts.

Checked with the real code (K = 2): **SSE picks the wrong cut [0, 7, 8]**, **GaussVar picks [0, 4, 8]**
(GaussVar cost 20.2 for one piece vs −4.7 when split at 4). Negative costs are fine: the DP only compares totals.

Where it comes from: for Gaussian data, `length · ln(variance)` is (up to constants) the negative log-likelihood of the slice. A good split = a split under which the data is most likely. You do not need to derive it; you need to say "it measures how spread out each piece is, and mixing a quiet piece with a loud piece is expensive".

**It also catches mean shifts**: two different levels inside one slice make that slice's variance larger, so E2 shows GaussVar 0.0 error on the ECG signal too. SSE is the simpler, natural model when only the level changes.

---

## 3. The O(1) trick: prefix sums

Computing SSE by looping over the slice costs O(length). The DP asks for about K·n²/2 costs, so that would make the whole method O(K·n³). Prefix sums make each cost **one subtraction**.

**Build once, O(n):**

```
S1[t] = x[0] + … + x[t−1]           (sum of the first t values)
S2[t] = x[0]² + … + x[t−1]²         (sum of the first t squares)
S1[0] = S2[0] = 0
```

**Any slice sum:** `sum(x[i:j]) = S1[j] − S1[i]`. Same for squares with S2.

**SSE from the two sums** (algebra of the variance: Σ(v − mean)² = Σv² − (Σv)²/m):

```
SSE(i, j) = (S2[j] − S2[i]) − (S1[j] − S1[i])² / (j − i)
```

Worked example, `x = [1, 1, 2, 9, 10, 9]`:

```
t       0   1   2   3    4    5    6
S1      0   1   2   4   13   23   32
S2      0   1   2   6   87  187  268

SSE(0, 3) = (6 − 0) − (4 − 0)² / 3        = 6 − 5.333   = 0.667   ([1, 1, 2])
SSE(3, 6) = (268 − 6) − (32 − 4)² / 3     = 262 − 261.33 = 0.667   ([9, 10, 9])
```

These match the DP table in `dp_segmentation_details.md` (dp[1][3] = 0.667, dp[2][6] = 0.667 + 0.667 = 1.33).

**Cost of the cost model:** O(n) time and O(n) memory to build S1 and S2, then O(1) per query. So the engine's total stays O(K·n²).

---

## 4. Decisions taken in costs.py

| # | Decision | Why |
| --- | --- | --- |
| 1 | The signal is **mean-centred** before building S1, S2 | Subtracting the same number from every value does not change any SSE, but keeps the sums small. Big sums minus big sums lose digits (rounding error) |
| 2 | SSE is **clamped at 0** | Rounding can give −0.0000000000001 for a perfectly flat slice; a negative "spread" is meaningless and would break the log |
| 3 | GaussVar **eps = 0.001 · var(x) + 1e-12** (relative, not a fixed tiny number) | A 1-sample slice has variance 0 and ln(0) = −∞. With a fixed tiny eps, very short slices become hugely "cheap", so the DP would be rewarded for chopping off single samples. Relative to the signal, eps is a sensible floor; the 1e-12 keeps a constant signal finite |
| 4 | Use **min_len ≥ 5 with gauss_var** (GUI presets and experiments do) | Same reason: a variance from 1 or 2 samples is not meaningful |
| 5 | `cost_many(i_array, j)` provided | Hakeem's engine uses it automatically when present. Same numbers, one numpy call per table cell instead of a Python loop: n = 4000 runs in about 0.2 s |
| 6 | `ValueError` for empty, NaN/inf, non-1-D signal, unknown kind, or `cost(i, j)` outside 0 ≤ i < j ≤ n | Clear message instead of a silent wrong number; matches the project contract |

### Self-check (`python costs.py`)

- 2000 random slices: SSE and GaussVar from the O(1) formula equal a slow direct numpy calculation (worst relative error about 1e-12).
- `cost_many` gives the same numbers as `cost`.
- Fixed values: SSE([1,1,2]) = 2/3, SSE([9,10,9]) = 2/3, one sample = 0, constant signal = 0 and still finite for GaussVar.
- Every invalid input listed above raises `ValueError`.

---

## 5. Test signals (`make_test_signal(kind, noise=1, seed=0)`)

We generate signals where **we know the true answer**, so we can measure the error. `noise` multiplies the background noise (2 = twice as noisy); `seed` fixes the random numbers so every run is identical.

| Name | n | What it imitates | True boundaries | Best cost |
| --- | --- | --- | --- | --- |
| `eeg_seizure` | 1000 | quiet EEG, seizure (big rhythmic wave, mean still 0), quiet again | [0, 400, 600, 1000] | gauss_var |
| `ecg_rate_step` | 300 beats | heart rate 70 bpm, tachycardia 110 bpm, recovery 75 bpm | [0, 120, 220, 300] | sse |
| `three_regime` | 600 | generic level changes 0, 3, −2 | [0, 200, 400, 600] | sse |
| `eeg_with_artifact` | 1000 | `eeg_seizure` + a 4-sample electrode "pop" at 150 | [0, 400, 600, 1000] | gauss_var |
| `tiny6`, `tiny8` | 6, 8 | hand-checkable arrays for slides | [0, 3, 6], [0, 3, 6, 8] | sse |

`SUGGESTED[name]` gives the (K, cost, min_len) to use for each; the GUI presets use the same table.

### Error metric: `boundary_error(found, true)`

For each **true** change point, the distance (in samples) to the nearest **found** change point; then the average. 0 = every change found exactly. Example: true cuts 400 and 600, found 401 and 599 → (1 + 1)/2 = **1.0**.

---

## 6. The five experiments and what they found

Each block: the question, what was run, the result, and a ready paragraph for the report.

### E1: How many segments? (elbow, `e1_elbow.png`)

- **Run:** one DP with K = 8. The rows of the dp table do not depend on K, so `dp[k][n]` for k = 1…8 comes from one run.
- **Result:** EEG (gauss_var) cost drops by 206 (K 1→2) and 346 (2→3), then only 8 (3→4). ECG (sse) drops by 40,320 and 56,389, then only 61.
- **Report paragraph:** The total cost always decreases as K grows, because more segments can only fit the data better. The useful signal is *how much* it decreases. On both signals the drop is large up to K = 3 and almost flat afterwards, so the "elbow" points to the true number of regimes. This gives a practical way to choose K when it is unknown, and it costs nothing extra because one DP run already contains every k ≤ K.

### E2: Which cost model? (`e2_cost_models.png`)

- **Run:** both costs on both signals, true K, 10 random seeds each.
- **Result (mean boundary error, samples):** EEG: sse **97.5**, gauss_var **1.1**. ECG: sse **0.0**, gauss_var **0.0**.
- **Report paragraph:** On the EEG-like signal the seizure changes the amplitude but not the mean, so SSE cannot see it and places its cuts about 100 samples away from the truth, while GaussVar finds the seizure within about one sample. On the heart-rate signal the level changes, and both costs are exact: GaussVar also responds to mean shifts because mixing two levels raises a slice's variance. The cost model must match the physiology of the change; the DP itself is unchanged.

### E3: How much noise can it take? (`e3_noise.png`)

- **Run:** noise ×0.5 … ×4, 10 seeds each, suggested cost per signal.
- **Result:** EEG error ≤ 3.7 samples up to ×2, then 23.7 at ×3 and 180.6 at ×4. ECG ≤ 0.35 samples even at ×4.
- **Why EEG breaks:** at ×1 the background variance is 1 and the seizure's is 1 + 8 = 9 (a 9× jump). At ×4 the background is 16 and the seizure 16 + 8 = 24, only 1.5×, so the two regimes look almost alike. The ECG step (40 bpm) stays large compared with its noise.
- **Report paragraph:** Accuracy degrades gracefully: the boundaries stay within a few samples until the noise variance approaches the seizure's own variance, after which the regimes are no longer statistically distinguishable and errors grow quickly. This matches the expectation that any segmentation is limited by the contrast between regimes, not by the search, which is exact.

### E4: What does min_len do? (`e4_min_len.png`)

`min_len` does not decide *whether* the seizure is found; it sets **the shortest segment allowed**.

- **Too many segments (eeg_seizure, K = 6 while the truth is 3):** with min_len = 1 the 3 extra segments become junk slivers of 4–5 samples inside the seizure (cuts at 532, 537, 541). With min_len ≥ 20 the shortest segment is 97 samples and the seizure edges stay at 401 and 599.
- **Artifact (eeg_with_artifact, K = 5):** with min_len = 1 the DP cuts the 4-sample electrode pop out exactly (150–154), which isolates the artifact. With min_len = 5 the piece must be one sample longer (149–154). With larger min_len it cannot, and the artifact segment widens (e.g. 129–179 at min_len = 50).
- **Limitation found (eeg_with_artifact, K = 3):** the spike "steals" one cut (boundaries [0, 150, 599, 1000]) for every min_len. min_len cannot fix this; more segments do. The pop needs two cuts of its own, so K = 5 (two for the pop, two for the seizure) finds the seizure on all 5 seeds tried. K = 4 is not reliable: with min_len = 5 it still misses the seizure start on all 5 seeds, with min_len = 20 on 1 of 5.
- **Report paragraph:** The minimum segment length encodes a physiological prior: a real state such as a seizure lasts longer than a few samples. It prevents meaningless slivers when K is larger than needed, but it also prevents isolating genuinely short events such as electrode artifacts, so its value is a trade-off that depends on what the user wants to detect. A strong artifact with too small a K is a failure mode that min_len cannot fix.

### E5: Is the runtime really O(K·n²)? (`e5_runtime.png`)

- **Run:** K = 3, plain loop (vector path hidden, every `cost()` call counted) for n = 100…800; vectorized path for n up to 4000.
- **Result:** slope of log(time) vs log(n) ≈ **2.0** (it is a measured time, so it changes a little: 1.99 to 2.06 in four runs, 1.88 in another); slope of the call count = **2.00**. At n = 800 the engine made **639,201** cost calls. Vectorized n = 4000 takes 0.2 to 0.6 s, depending on the computer.
- **Exact count (good TA answer):** row k = 1 only tries i = 0 (n calls); each row k ≥ 2 tries (n−k+1)(n−k+2)/2. For n = 800, K = 3: 800 + 319,600 + 318,801 = **639,201**, i.e. about (K−1)·n²/2.
- **Report paragraph:** Measured runtime grows with slope 2 on a log–log scale and the number of cost evaluations closely matches the predicted (K−1)n²/2 (639,201 against 640,000 for n = 800, K = 3), confirming the O(K·n²) analysis. Prefix sums are essential: without O(1) costs the method would be O(K·n³). Vectorizing the inner minimum does not change the complexity but removes Python overhead, making recordings of several thousand samples interactive.

---

## 7. Slides for Part 3 (3 slides)

1. **"How do we measure a bad segment?"** The `[0,0,0,0, −5,5,−5,5]` picture: SSE sees no change, GaussVar does. Formulas of both costs in one line each. Box: "SSE → level changes (ECG rate). GaussVar → amplitude changes (EEG seizure)."
2. **"O(1) cost with prefix sums"** The S1/S2 table for `[1,1,2,9,10,9]` and the SSE(0,3) = 0.667 calculation. Box: "built once in O(n); every cost is one subtraction, so the DP stays O(K n²)."
3. **"Results"** E2 bar chart (EEG: 97.5 vs 1.1) + E1 elbow + E5 slope of about 2. One sentence under each.
   (E3 and E4 go in the report; show them only if time allows.)

---

## 8. Questions the TA may ask

- **Why prefix sums?** Each cost becomes O(1) instead of O(length), keeping the DP at O(K n²) instead of O(K n³).
- **Why does SSE fail on the seizure?** The seizure keeps the same mean; SSE only measures spread around each piece's own mean, and splitting a mean-0 signal into mean-0 pieces does not lower it.
- **Why the log in GaussVar?** `length · ln(variance)` is the Gaussian negative log-likelihood (up to constants); it makes mixing a quiet and a loud piece expensive.
- **What is eps for?** A variance floor so a 1-sample slice (variance 0) does not give ln(0) = −∞; it is relative to the signal's variance so short slices are not unfairly cheap.
- **Why centre the signal?** It does not change any SSE but keeps the prefix sums small, so subtracting them loses fewer digits.
- **How do you choose K?** The elbow in E1: cost vs K flattens after the true K, and one DP run gives every k.
- **How do you know the cost code is right?** `python costs.py` compares 2000 random slices with direct numpy; Person 1's stress test compares the whole DP with brute force.
- **Is it really O(K n²)?** E5: log–log slope of about 2 and an exact call count of 639,201 for n = 800, K = 3.
- **Limitations?** K must be chosen; regimes are assumed steady inside; cost must match the type of change; a strong short artifact can steal a cut when K is too small.

---

## 9. Notes for the other people

- **Person 1 (tests):** `make_cost(x, "sse")` is ready. Build it from the same `x` you segment. For brute force use the same cost object. `make_test_signal("tiny6")` and `"tiny8"` have hand-checked answers ([0, 3, 6] and [0, 3, 6, 8]).
- **Person 2 (engine):** `cost_many` is implemented for both costs, so the vector path is always used.
- **Person 4 (GUI):** presets = `SIGNAL_KINDS` + `SUGGESTED` + `make_test_signal` from `experiments.py`. Default `min_len` 5 for gauss_var.
- **Person 5 (report):** every figure is in `results/`; the report paragraphs are in section 6. `results/*.png` and `*.csv` are git-ignored, so run `python experiments.py` before building the report, or copy the PNGs into `report/`.

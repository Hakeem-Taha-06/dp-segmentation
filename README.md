<h1 align="center">Optimal EEG / ECG Segmentation<br><sub>with Dynamic Programming</sub></h1>

<p align="center">
  Cut a biomedical signal into its natural pieces (<b>normal</b>, <b>seizure</b>, <b>fast heart rate</b>)<br>
  and prove that no other cut is better.
</p>

<p align="center">
  <img src="docs/images/gui_eeg.png" alt="The application finding a seizure in an EEG signal" width="100%">
</p>
<p align="center"><sub>The application on a synthetic EEG: the seizure between samples 400 and 600 is found at 401 and 599.</sub></p>

---

## Contents

1. [The problem](#1-the-problem)
2. [The idea: dynamic programming](#2-the-idea-dynamic-programming)
3. [A worked example](#3-a-worked-example)
4. [Two ways to measure a piece](#4-two-ways-to-measure-a-piece)
5. [The application](#5-the-application)
6. [Experiments](#6-experiments)
7. [How we know it is correct](#7-how-we-know-it-is-correct)
8. [Quick start](#8-quick-start)
9. [Project structure](#9-project-structure)
10. [Team](#10-team)

---

## 1. The problem

An EEG or ECG recording is a long list of numbers. Its behaviour changes at a few moments: a
seizure starts, the heart speeds up, it calms down again. We want the computer to find those moments.

> **Cut a signal of `n` samples into exactly `K` consecutive pieces, so that the total cost is as low as possible.**
> A piece is *cheap* when it looks like one steady behaviour and *expensive* when it mixes two.

Trying every possible cut works for tiny signals, but not for real ones:

| Signal | Ways to place the cuts | Dynamic programming |
| :--- | ---: | ---: |
| n = 8, K = 3 | 21 | 57 steps |
| n = 1000, K = 3 | about 500,000 | about 1 million steps |
| n = 1000, K = 6 | **about 8,200,000,000,000** | **about 2.5 million steps** |

## 2. The idea: dynamic programming

Look only at the **last piece**. If it starts at sample `i`, then everything before `i` must also
be cut in the best possible way. That is the same problem, only smaller, so we solve the small
problems first and keep their answers in a table:

$$
dp[k][j] \;=\; \min_{i} \Big( \underbrace{dp[k-1][i]}_{\text{best cut of the first } i \text{ samples}} \;+\; \underbrace{cost(i, j)}_{\text{the last piece } x[i:j]} \Big)
$$

`dp[k][j]` is the lowest cost of cutting the first `j` samples into `k` pieces. The answer is
`dp[K][n]`. Every cell also remembers its best `i` (the *parent*), so walking back from
`dp[K][n]` gives the cuts. This walk is called **backtracking**.

```mermaid
flowchart LR
    A["Signal<br/>x[0..n-1]"] --> B["Cost of a piece<br/>prefix sums, O(1)"]
    B --> C["Fill the dp table<br/>row by row, O(K·n²)"]
    C --> D["Backtrack<br/>follow the parents"]
    D --> E["Cuts<br/>[0, b1, ..., n]"]
    E --> F["Plots, application<br/>and experiments"]
```

| | Time | Memory |
| :--- | :--- | :--- |
| One piece cost | O(1), after an O(n) pass for the prefix sums | O(n) |
| Whole segmentation | O(K·n²) | O(K·n) |

## 3. A worked example

The signal `2 2 3 8 9 8 1 2` with K = 3. By eye the answer is `2 2 3 | 8 9 8 | 1 2`, and the DP agrees.

<p align="center">
  <img src="docs/images/tiny8_dp.png" alt="tiny8: signal, dp table with the backtracking path, and the cost surface" width="100%">
</p>

- **Top:** the signal, with the three pieces and their means.
- **Bottom left:** the dp table. Backtracking starts at `dp[3][8] = 1.83` and follows the arrows to `dp[0][0]`.
- **Bottom right:** every possible pair of cuts as a 3D surface. The DP's answer (3, 6) is its lowest point.

```
Step 1: dp[3][8] = 1.83  ->  last piece x[6:8] = 1 2     cost 0.5    comes from dp[2][6]
Step 2: dp[2][6] = 1.33  ->  piece      x[3:6] = 8 9 8   cost 0.667  comes from dp[1][3]
Step 3: dp[1][3] = 0.667 ->  piece      x[0:3] = 2 2 3   cost 0.667  comes from dp[0][0]
Total: 0.667 + 0.667 + 0.5 = 1.83        Cuts: [0, 3, 6, 8]
```

## 4. Two ways to measure a piece

| Cost | Formula | It notices a change of… | Use it for |
| :--- | :--- | :--- | :--- |
| `sse` | sum of (sample − mean)² | **level** (the mean moves) | ECG heart rate: 70 → 110 → 75 bpm |
| `gauss_var` | length × ln(variance) | **spread** (the amplitude grows) | EEG seizure: same mean, much bigger waves |

Both are computed in **O(1)** from two running totals, the sum `S1` and the sum of squares `S2`:

$$
SSE(i, j) = \big(S_2[j]-S_2[i]\big) - \frac{\big(S_1[j]-S_1[i]\big)^2}{j-i}
$$

**Why the choice matters:** a seizure keeps the mean at 0 and only makes the waves bigger.
`sse` sees no change in the mean, so it misses the seizure by about 100 samples. `gauss_var`
finds it within about one sample (experiment E2 below).

## 5. The application

```
python gui.py
```

<table>
<tr>
<td width="50%"><img src="docs/images/gui_why.png" alt="Pointing at a dp cell"></td>
<td width="50%"><img src="docs/images/gui_3d.png" alt="All cuts in 3D"></td>
</tr>
<tr>
<td><b>Why does a cell have its value?</b> Point at any dp cell. The plot underneath tries every
last cut <code>i</code> and marks the cheapest. Here <code>dp[2][532] = 289.5</code>, reached at <code>i = 401</code>.</td>
<td><b>All cuts in 3D</b> (K = 3). Every point is one pair of cuts and its height is the total
cost. The DP's answer is the lowest point. Drag to turn it.</td>
</tr>
</table>

| Feature | What it shows |
| :--- | :--- |
| **Signal** | the cuts found (red) and the true cuts (dashed) |
| **DP table** | the table as a heatmap, with the backtracking path |
| **Play / Previous / Next / Show all** | the table filling up, then the backtracking step by step |
| **Cost by K** | total cost for K = 1, 2, 3, … : the elbow shows the right K |
| **Numbers** | every segment, every backtracking step, and the dp table as text |
| **Beat the DP** | drag your own cuts and compare their cost with the optimum |
| **Load file / Save figure** | open a one-column CSV, save the picture as PNG |

Six test signals are built in: EEG seizure, EEG seizure with an electrode artifact, ECG
heart-rate step, three mean levels, and the two small hand-checked examples.

## 6. Experiments

`python experiments.py` runs all five and writes the figures and CSV files to `results/`.

| | Question | Answer |
| :---: | :--- | :--- |
| **E1** | How do we choose K? | The cost drops sharply until the true K = 3, then hardly moves (EEG: −206, −346, then only −8). |
| **E2** | Which cost finds the seizure? | `gauss_var`: mean error **1.1** samples. `sse`: **97.5** samples. On ECG both are exact. |
| **E3** | How much noise can it take? | EEG stays accurate up to 2× noise (3.7 samples), then fails (23.7 at 3×, 180.6 at 4×). ECG stays within 0.35. |
| **E4** | What does `min_len` do? | It sets the shortest allowed piece. A 4-sample electrode spike needs its own two cuts, so K = 5 is needed to find both the spike and the seizure. |
| **E5** | Is it really O(n²)? | Yes: the number of cost calls grows with slope **2.00** on a log-log plot. At n = 800, K = 3: 639,201 calls, close to (K−1)·n²/2 = 640,000. |

<table>
<tr>
<td width="50%"><img src="docs/images/e1_elbow.png" alt="E1: total cost against K"><br><sub><b>E1:</b> the elbow at the true K = 3.</sub></td>
<td width="50%"><img src="docs/images/e2_cost_models.png" alt="E2: sse against gauss_var"><br><sub><b>E2:</b> <code>sse</code> misses the seizure, <code>gauss_var</code> finds it.</sub></td>
</tr>
<tr>
<td><img src="docs/images/e3_noise.png" alt="E3: error against noise"><br><sub><b>E3:</b> accuracy as the signal gets noisier.</sub></td>
<td><img src="docs/images/e5_runtime.png" alt="E5: runtime and cost calls against n"><br><sub><b>E5:</b> time and work grow like n². The measured time slope changes a little from run to run; the number of cost calls does not.</sub></td>
</tr>
</table>

## 7. How we know it is correct

1. **The proof.** The best cut of the first `j` samples always ends with a best cut of the
   samples before its last piece. Otherwise that part could be replaced by a cheaper one. This is
   exactly what the formula above uses, so every cell holds the true minimum.
2. **Brute force.** `brute_force.py` tries every possible cut of a small signal. It is slow, but
   obviously right.
3. **Tests.** `python tests.py` checks:

| Group | What is checked |
| :--- | :--- |
| Correctness | hand-solved examples (`[0,3,6]` cost 4/3, `[0,3,6,8]` cost 11/6, `[1,1,5,5]` cost 0) and synthetic signals with known cuts |
| Edge cases | K = 1, K = n, a single sample, a flat signal with many equal answers, a `min_len` that changes the answer |
| Bad input | empty, NaN, infinity, wrong K or `min_len`, bad files: each gives a clear error |
| Stress | **500 random signals**, both costs: the DP cost always equals the brute-force cost |

```
PASS 1 correctness: 3 hand-checked signals, 3 synthetic signals
PASS 2 edge cases: K=1, K=n, n=1, ties, binding min_len, loader, downsample, synthetic
PASS 3 bad input: every invalid input raises a clear error
PASS 4 stress: 500 random signals (n <= 14, sse and gauss_var) match brute force

ALL TESTS PASSED
```

## 8. Quick start

```bash
pip install -r requirements.txt          # numpy and matplotlib

python gui.py                            # the application
python tests.py                          # all tests
python main.py --demo                    # every test signal with its suggested settings
python main.py --signal tiny8 --K 3      # one signal: the dp table and the backtracking steps
python main.py --file my.csv --K 3 --cost gauss_var --min_len 5
python experiments.py                    # the five experiments, written to results/
```

A signal file has one number per line. The application shortens files longer than 2000 samples.
Tested with Python 3.11, numpy 2.4 and matplotlib 3.11.

## 9. Project structure

```
dp-segmentation/
├── common.py           shared types: SegmentationResult, CostModel
├── dp_segmenter.py     the DP: fill the table, backtrack, print the table and the steps
├── costs.py            sse and gauss_var, each in O(1) with prefix sums
├── brute_force.py      tries every cut; the reference answer for the tests
├── tests.py            correctness, edge cases, bad input, 500 random signals
├── data_loader.py      read a CSV signal, shorten long signals
├── synthetic.py        build test signals with known cuts
├── experiments.py      experiments E1–E5 and the built-in test signals
├── plotting.py         every picture, in one ECG-paper style
├── gui.py              the application (Tkinter + Matplotlib)
├── main.py             the command line
├── report/             detailed notes for each part, with likely questions and answers
└── docs/images/        the pictures in this README
```

Data conventions: indices start at 0, a piece is the half-open slice `x[a:b]`, and the cuts are
written as `[0, b1, ..., n]`. Bad input raises `ValueError` with a clear message.

## 10. Team

<table>
<tr>
<td align="center" width="33%">
<a href="https://github.com/Hakeem-Taha-06"><img src="https://github.com/Hakeem-Taha-06.png" width="90" alt=""><br><b>Hakeem Taha</b></a><br>
<sub>Project structure and shared contract<br>DP engine and backtracking</sub>
</td>
<td align="center" width="33%">
<a href="https://github.com/YomnaSabry172"><img src="https://github.com/YomnaSabry172.png" width="90" alt=""><br><b>Yomna Sabry</b></a><br>
<sub>Cost models and experiments<br>Plots, application and command line<br>Tests and documentation</sub>
</td>
<td align="center" width="33%">
<a href="https://github.com/fady-nasser"><img src="https://github.com/fady-nasser.png" width="90" alt=""><br><b>Fady Naser</b></a><br>
<sub>Data loading and synthetic signals<br>Brute force and test suite</sub>
</td>
</tr>
</table>

<p align="center"><sub>Algorithms course project · 3rd year Biomedical Engineering</sub></p>

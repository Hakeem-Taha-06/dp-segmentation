# plotting.py and gui.py: how to use them and how to explain them

```
python gui.py            opens the window
python plotting.py       writes results/plot_demo.png without opening a window
```

## 1. The idea in three sentences

- `plotting.py` draws. Each function draws one picture on the axes it is given.
- `gui.py` listens. It reads the controls, calls `make_cost` and `segment`, then calls the drawing
  functions.
- No DP is computed in the GUI: it only shows what `segment()` returned.

## 2. What is on the screen

The signal is always on top. The tabs under it show one picture at a time. Sample j of the signal and
column j of the table are on the same vertical line, so a cut can be followed straight down.

| Part or tab | What it shows |
| --- | --- |
| Signal | The cuts (crimson) and the true cuts (dashed). Inside each segment: its mean (sse) or mean ± 1 standard deviation (gauss_var) |
| DP table | `dp[k][j]`, pale = cheap, dark = expensive, grey = impossible. The line or arrows are the backtracking path |
| Why is dp[k][j] = ... | Under the table, once you point at a cell or press Next. `dp[k-1][i] + cost(i, j)` for every previous cut i. The lowest point is the value in the table |
| All cuts in 3D | K = 3 only. Each point is one pair of cuts, the height is the total cost. The DP's answer is the lowest point |
| Cost by K | Total cost for each K: the elbow |
| Numbers | The same result as text |

Crimson is always the DP, blue is always the user.

## 3. What you can do

- **Point at a table cell:** see why it has its value.
- **Play (Space), Next, Previous (arrow keys):** fill the table, then follow the backtracking.
- **Small arrows of the K box:** see another K at once.
- **Beat the DP:** drag your own cuts, then reveal the optimum.
- **More settings:** noise, seed, min_len, load a file, save the figure.
- After typing a number, press Enter or Run.

## 4. Demo (about 2 minutes)

1. **EEG: seizure, "Beat the DP".** Drag the two blue cuts, then press "Reveal the DP". "Nobody can
   get a lower cost: the DP always finds the lowest."
2. **3D surface** (it opens by itself). Turn it. "Every point is one way to cut. The DP finds the bottom of the valley
   without trying every point."
3. **Tiny, 8 samples, Next three times.** "The last segment is x[6:8], so go to dp[2][6]. Then
   x[3:6], so go to dp[1][3]. Then x[0:3], and we are at dp[0][0]."
4. **EEG: seizure, click sse.** The cuts jump from 401 and 599 to 526 and 531. "The seizure changes
   the amplitude, not the mean, so sse cannot see it. Same DP, different cost."

## 5. Questions you may get

- **How can K change without a new run?** Row k of the table does not depend on K. The
  answer for K = k is already in `dp[k][n]`, so one run holds them all. The window always solves up to K = 6
  when the signal is long enough; a larger K starts a new run.
- **What does the 3D surface compute?** `cost(0, a) + cost(a, b) + cost(b, n)` on a grid of pairs
  (a, b). The DP does not use it. It is only there to show that the DP's answer is the lowest point.
- **Why only K = 3?** K = 3 has two cuts: two axes for the cuts and one for the cost. More cuts
  would need more than three dimensions.
- **Why is dragging smooth?** The fixed part of the picture is saved once, and only the moving part
  is drawn again. This is called blitting.
- **What happens on bad input?** `segment()` raises a `ValueError`. All errors go through one
  function, `on_error`, which shows a dialog. The previous result stays on screen.
- **Why does the colour scale stop before the maximum?** A few huge cells would make all the others
  look the same, so it stops at the 95th percentile.

## 6. Where to look in the code

You do not need to know every line: most of `gui.py` is layout and colours. These carry the ideas:

| Function | Idea |
| --- | --- |
| `run` (gui.py) | Read the controls, `make_cost`, `segment`, show the result |
| `result_for_k` (gui.py) | Read the answer for a smaller K from the same table |
| `_draw_step` (gui.py) | One backtracking step: path, segment, reason |
| `on_error` (gui.py) | Every error becomes a dialog |
| `plot_candidates` (plotting.py) | The recurrence for one cell, drawn |
| `landscape` (plotting.py) | Total cost for every pair of cuts |

## 7. Known limits

- Files: one column of numbers, no header. Longer than 2000 samples: downsampled, and the boundaries
  then count the downsampled samples.
- The window accepts K up to 20. `segment()` has no such limit.
- The window does not respond while the DP is running.
- Tested on Windows only.

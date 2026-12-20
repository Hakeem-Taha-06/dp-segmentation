# plotting.py and gui.py: what the window shows, demo script and decisions

Owner: Person 4. The code keeps short docstrings; the longer explanations live here.

## 1. What it shows and how to run it

```
python gui.py            opens the window
python plotting.py       writes results/plot_demo.png (tiny8, K = 3) without opening a window
```

`python main.py --gui` will open the same window once `main.py` exists.

| Part of the window | Content |
| --- | --- |
| Left | Signal (preset or file), noise and seed, K, cost, min_len, Run, Save figure |
| Top plot | The signal, one coloured span per segment, the mean of each segment, found boundaries (red) and true boundaries (dashed black, presets only) |
| Bottom plot | The dp table as a heatmap, with the backtracking path on top |
| Under the plots | Previous, Next, Show all. The Left and Right arrow keys do the same as Previous and Next |
| Text panel | Total cost, boundaries, segment table, backtracking steps, and the dp table as text when n <= 20 |
| Status bar | Running time, downsampling notes, last error |

A preset fills in its suggested K, cost and min_len. You can change them before pressing Run.
A new noise or seed value is used at the next Run.

## 2. Demo script (about 2 minutes)

**Part 1: follow the algorithm by hand (about 1 minute).**

1. Choose "Tiny, 8 samples" and press Run. The signal is `[2, 2, 3, 8, 9, 8, 1, 2]`.
2. "Each cell dp[k][j] is the cheapest way to cut the first j samples into k segments. The answer
   is the bottom-right cell: 1.83." It is already outlined (step 0).
3. Press Next. "The best last segment is x[6:8], so we jump to dp[2][6]." The same segment lights
   up in the signal.
4. Press Next. "The segment before it is x[3:6], so we jump to dp[1][3]."
5. Press Next. "The first segment is x[0:3], and we reach dp[0][0]. Boundaries: 0, 3, 6, 8."

**Part 2: the cost must match the signal (about 40 seconds).**

1. Choose "EEG: seizure" and press Run (gauss_var). The cuts are 401 and 599; the true ones are
   400 and 600.
2. Change the cost to sse and press Run. The cuts move to 526 and 531, inside the seizure.
3. "The seizure changes the amplitude, not the mean. SSE only looks at the mean, so it misses it.
   The DP is the same in both runs; only the cost changed."

**Part 3: bad input (about 15 seconds).**

1. Choose "Tiny, 8 samples", type 9 in K and press Run.
2. The dialog says "K = 9 is larger than the signal length n = 8". Close it, set K back to 3 and
   press Run: the window still works.

## 3. How the pictures map to the DP

| Picture | In the algorithm |
| --- | --- |
| Heatmap cell in row k, column j | `dp[k][j]`. Darker means more expensive |
| Light grey cell (∞) | Impossible: j samples cannot be cut into k segments of at least min_len |
| Outlined cell at step 0 | `dp[K][n]`, the answer and the start of backtracking |
| Arrow from (k, j) to (k-1, i) | `parent[k][j] = i`: the k-th segment is `x[i:j]` |
| Thick coloured outlines and arrow | The current step. The colour is the colour of its segment in the top plot |
| Thin black outlines and arrows | Steps already done |
| Coloured spans in the top plot | The final segments |

The two plots line up: the boundary line for b sits exactly above column j = b of the table. A
boundary b separates samples b-1 and b, so its line is drawn at b - 0.5. In the tiny signals,
boundary 3 is therefore the line between samples 2 and 3.

## 4. Decisions and known limits

| Decision | Why |
| --- | --- |
| The colour scale stops at the 95th percentile of the table | A few huge cells would make everything else look the same. The arrow tip on the colourbar shows that larger values exist. The numbers in the cells are always the true ones |
| Numbers in the cells only when n <= 20 | They are not readable in longer tables |
| In long tables the outlines are drawn wider than one cell | With n = 1000 a cell is about one pixel wide |
| `plot_backtrack` accepts `step=-1` | It means "nothing traced yet", which is step 0 in the window |
| Show all jumps to the last step | Same picture as pressing Next until the end |
| K is limited to 20 in the window | More rows are not readable. `segment()` itself has no such limit |
| `load_signal` and `downsample` are used when they exist | Until Person 1 finishes them, the window uses `numpy.loadtxt` with the same checks, and keeps every m-th sample. No change is needed here afterwards |
| Files longer than 2000 samples are downsampled | Keeps the window responsive. The status bar says so |
| All errors go through one function, `_on_error` | No button can crash the window. A failed Run leaves the previous result on screen |

Known limits:

- After downsampling, boundaries count downsampled samples, not samples of the original file.
- Keeping every m-th sample can distort fast rhythms. A proper `downsample()` should filter first.
- A file must have one column of numbers and no header line.
- Noise and seed have no effect on the two tiny presets, because those are fixed arrays.
- With n = 20 and large K, the numbers in the cells become very small. The text panel has the same table.
- The warning for more than 3000 samples cannot appear at the moment, because presets have at
  most 1000 samples and files are cut to 2000. It is there in case those limits change.
- The window does not respond while the DP is running.
- Tested on Windows only. The code uses nothing specific to Windows.

## 5. Slide suggestions

1. **"Following the table"**: screenshot of the window with tiny8 at step 2 of 3. Caption: "Each
   arrow is one parent pointer. The highlighted cells and the highlighted segment are the same step."
2. **"Same DP, different cost"**: two saved figures of the EEG seizure, gauss_var next to sse.
   Caption: "gauss_var cuts at 401 and 599 (truth: 400 and 600). sse cuts at 526 and 531."

Use the Save figure button to make these pictures (PNG, 200 dpi). For the first one, take a
screenshot if the buttons and the text panel should be visible.

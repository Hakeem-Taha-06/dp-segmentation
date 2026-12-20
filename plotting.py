"""Every picture of the project, drawn in one style: an ECG paper strip.

    plot_segmentation   the signal on ECG paper, with the cuts the DP found
    plot_dp_table       the dp table as a heatmap
    plot_backtrack      the path followed by backtracking, drawn on top of the table
    plot_candidates     why one cell has its value: every previous cut i and the cheapest one
    plot_landscape      K = 3 in 3D: the total cost of every possible pair of cuts
    plot_cost_by_k      total cost against the number of segments (the elbow)

Each function draws on the axes it is given and never opens a window, so the GUI and the
report share them. Colours always mean the same thing:
    crimson = what the DP found      blue = what the user drew      ink = the data
    pale to dark plum = cheap to expensive

Run ``python plotting.py`` to write results/plot_demo.png without the GUI.
"""
from __future__ import annotations

import numpy as np
from matplotlib import font_manager, patheffects, rcParams
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

from common import segments_from_boundaries

PAPER = "#fffaf9"
GRID_MINOR = "#fce6e4"
GRID_MAJOR = "#f5c0be"
INK = "#1b2138"
MUTED = "#6a6579"
DP_RED = "#cf0f3c"
PEN_BLUE = "#1450d2"
TINT = "#ffb27d"            # highlighter behind a segment
LEVEL = "#5c1049"           # mean (or mean +/- std) inside a segment
IMPOSSIBLE = "#eeebef"      # dp cells that are inf
COST_CMAP = LinearSegmentedColormap.from_list(
    "cost", ["#fde7e0", "#f9b4a4", "#e8485f", "#98154e", "#3a0b3b"])

MARKER_MAX_N = 60       # show individual samples as dots up to this length
ANNOTATE_MAX_N = 20     # write the numbers inside the dp cells up to this length
CLIP_PERCENTILE = 95    # the colour scale stops here; larger values share the darkest colour
LANDSCAPE_POINTS = 56   # grid points per side of the 3D surface


# ----------------------------------------------------------------------------------------
# Style helpers
# ----------------------------------------------------------------------------------------
def use_paper_style() -> None:
    """Set the fonts. The first installed family wins; DejaVu Sans (always present) is the fallback."""
    installed = set(font_manager.get_font_names())
    wanted = ("Bahnschrift", "DIN Alternate", "Roboto Condensed", "DejaVu Sans")
    rcParams["font.family"] = [name for name in wanted if name in installed] or ["DejaVu Sans"]


def format_cost(value: float) -> str:
    """Short text for a cost: 1.83, 388.5 or 4,912."""
    if abs(value) < 1e-6:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.1f}" if abs(value) >= 100 else f"{value:.3g}"


def _cost_ticks() -> FuncFormatter:
    return FuncFormatter(lambda v, _: f"{v:,g}")


def _clean(ax) -> None:
    """Remove the box and the tick marks; keep quiet labels."""
    ax.set_facecolor(PAPER)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which="both", length=0, labelsize=10, labelcolor=MUTED, pad=5)
    ax.xaxis.label.set(color=MUTED, size=10)
    ax.yaxis.label.set(color=MUTED, size=10)


def _size_px(ax) -> tuple[float, float]:
    """Width and height of the axes in pixels at 100 dpi (independent of screen scaling)."""
    box = ax.get_window_extent()
    to_px = 100.0 / ax.figure.dpi
    return max(box.width * to_px, 1.0), max(box.height * to_px, 1.0)


def _nice_step(span: float, length_px: float, target_px: float) -> float:
    """The 1-2-5 step whose spacing on screen is closest to target_px."""
    raw = span * target_px / length_px
    power = 10.0 ** np.floor(np.log10(raw))
    return float(min((m * power for m in (1, 2, 5, 10)), key=lambda s: abs(np.log(s / raw))))


def _paper_grid(ax) -> None:
    """ECG paper: every large square holds 5 small ones, and the lines sit on round values."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    width, height = _size_px(ax)
    step_x = max(1.0, _nice_step(x1 - x0, width, 48))
    step_y = _nice_step(y1 - y0, height, 48)
    for part, color, lw, z in ((5, GRID_MINOR, 0.6, 1.0), (1, GRID_MAJOR, 0.8, 1.1)):
        xs = np.arange(np.ceil(x0 / step_x * part), np.floor(x1 / step_x * part) + 1) * step_x / part
        ys = np.arange(np.ceil(y0 / step_y * part), np.floor(y1 / step_y * part) + 1) * step_y / part
        lines = [[(v, y0), (v, y1)] for v in xs] + [[(x0, v), (x1, v)] for v in ys]
        ax.add_collection(LineCollection(lines, colors=color, linewidths=lw, zorder=z), autolim=False)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.xaxis.set_major_locator(MultipleLocator(step_x * (2 if width / (x1 - x0) * step_x < 60 else 1)))
    ax.yaxis.set_major_locator(MultipleLocator(step_y))


# ----------------------------------------------------------------------------------------
# Signal
# ----------------------------------------------------------------------------------------
def _segment_strength(x, segments, kind: str) -> list[float]:
    """How strongly to tint each segment (0..1), from the quantity the cost model looks at.

    sse looks at the level, gauss_var at the spread. If a cost cannot tell two segments
    apart, they get the same tint: sse on the EEG seizure shows this clearly.
    """
    if kind == "gauss_var":
        spread = np.array([x[a:b].std() for a, b in segments])
        return list(spread / (spread.max() or 1.0))
    low, span = x.min(), np.ptp(x) or 1.0
    return [float((x[a:b].mean() - low) / span) for a, b in segments]


def plot_segmentation(ax, x, boundaries, true_boundaries=None, highlight=None, kind="sse",
                      show_found=True, highlight_label=""):
    """The signal on ECG paper with the cuts found by the DP (true cuts dashed).

    highlight=(i, j) marks x[i:j] with a caliper above the trace, labelled highlight_label.
    kind chooses what is drawn inside each segment: its mean (sse) or mean +/- one standard
    deviation (gauss_var), which is what that cost measures.
    show_found=False hides everything the DP found.

    A boundary b separates samples b-1 and b, so its line is drawn at b - 0.5.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    low, high = float(x.min()), float(x.max())
    span = (high - low) or 1.0
    _clean(ax)
    ax.set_xlim(-1, n)
    ax.set_ylim(low - 0.10 * span, high + 0.30 * span)      # free space above for labels
    _paper_grid(ax)
    ax.plot(np.arange(n), x, color=INK, lw=1.0 if n > MARKER_MAX_N else 1.6, zorder=3,
            solid_joinstyle="round", marker="o" if n <= MARKER_MAX_N else None, ms=6)

    handles = []
    above = ax.get_xaxis_transform()        # x in samples, y from 0 (bottom) to 1 (top)
    if show_found:
        segments = segments_from_boundaries(boundaries)
        for (a, b), strength in zip(segments, _segment_strength(x, segments, kind)):
            ax.axvspan(a - 0.5, b - 0.5, color=TINT, alpha=0.6 * strength ** 2, lw=0, zorder=2)
            mean, std = x[a:b].mean(), x[a:b].std()
            for level in ((mean - std, mean + std) if kind == "gauss_var" else (mean,)):
                ax.plot([a - 0.5, b - 0.5], [level, level], color=LEVEL, lw=1.6, zorder=4)
        per_px = (n + 1) / _size_px(ax)[0]
        last = -np.inf
        for b in boundaries[1:-1]:
            ax.axvline(b - 0.5, color=DP_RED, lw=2, zorder=5)
            if b - last > 42 * per_px:      # skip labels that would overlap the previous one
                ax.text(b - 0.5 + 6 * per_px, 0.10, str(b), transform=above, color=DP_RED,
                        fontsize=13, va="bottom", zorder=6,
                        path_effects=[patheffects.withStroke(linewidth=3, foreground=PAPER)])
                last = b
        handles.append(Line2D([], [], color=LEVEL, lw=1.6,
                              label="mean ± 1 std" if kind == "gauss_var" else "segment mean"))
        if len(boundaries) > 2:
            handles.append(Line2D([], [], color=DP_RED, lw=2, label="found boundary"))

    if true_boundaries is not None and len(true_boundaries) > 2:
        for b in true_boundaries[1:-1]:
            ax.axvline(b - 0.5, color=INK, lw=1.2, ls=(0, (4, 4)), zorder=5.5)
        handles.append(Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 4)), label="true boundary"))

    if highlight is not None and show_found:
        mark_segment(ax, *highlight, highlight_label)

    if handles:
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(handles),
                  frameon=False, fontsize=10, labelcolor=INK, borderaxespad=0.2, handlelength=1.6)


def mark_segment(ax, i, j, label=""):
    """Mark x[i:j] with a labelled caliper above the signal. Returns the artists."""
    above = ax.get_xaxis_transform()
    ends = [i - 0.5, j - 0.5]
    artists = ax.plot(ends, [0.90, 0.90], transform=above, color=DP_RED, lw=2.5, marker="|", ms=16,
                      mew=2.5, zorder=7, clip_on=False)
    if label:
        n = ax.get_xlim()[1]
        centre = min(max((i + j) / 2, 0.13 * n), 0.87 * n)      # keep the label inside the plot
        artists.append(ax.text(centre, 0.90, label, transform=above, color="white", fontsize=11,
                               ha="center", va="center", zorder=8,
                               bbox=dict(boxstyle="square,pad=0.35", facecolor=DP_RED, edgecolor="none")))
    return artists


# ----------------------------------------------------------------------------------------
# DP table
# ----------------------------------------------------------------------------------------
def plot_dp_table(ax, dp, annotate=None, cax=None):
    """DP table heatmap (k = 0 on top) with impossible (inf) cells in grey. Returns the image.

    annotate=None writes the numbers inside the cells when n <= 20; True / False forces it.
    cax: axes for the colourbar. When redrawing, pass the same (cleared) cax every time;
    without it each call adds a new colourbar.
    """
    dp = np.asarray(dp, dtype=float)
    K, n = dp.shape[0] - 1, dp.shape[1] - 1
    table = np.ma.masked_invalid(dp)
    finite = table.compressed()

    # A few huge cells would otherwise push everything else into the lightest colour.
    low, top = float(finite.min()), float(finite.max())
    high = float(np.percentile(finite, CLIP_PERCENTILE))
    if high <= low:
        high = top if top > low else low + 1.0
    cmap = COST_CMAP.copy()
    cmap.set_bad(IMPOSSIBLE)
    _clean(ax)
    image = ax.imshow(table, cmap=cmap, norm=Normalize(low, high), aspect="auto",
                      interpolation="nearest", origin="upper")
    # Thin paper gaps separate the rows (and the cells, when there are few enough to see).
    ax.hlines(np.arange(K) + 0.5, -0.5, n + 0.5, color=PAPER, lw=2 if K <= 10 else 0.8, zorder=2)
    if n <= ANNOTATE_MAX_N:
        ax.vlines(np.arange(n) + 0.5, -0.5, K + 0.5, color=PAPER, lw=2, zorder=2)

    extend = "max" if top > high else "neither"     # arrow tip = "larger values exist"
    where = {"cax": cax} if cax is not None else {"ax": ax, "fraction": 0.03, "pad": 0.02}
    bar = ax.figure.colorbar(image, extend=extend, ticks=MaxNLocator(3), **where)
    bar.set_label("dp[k][j] (best cost)", color=MUTED, size=10)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=10, labelcolor=MUTED)
    bar.ax.yaxis.set_major_formatter(_cost_ticks())

    if n <= ANNOTATE_MAX_N:
        ax.set_xticks(range(n + 1))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True, steps=[1, 2, 5, 10]))
    if K <= 6:
        ax.set_yticks(range(K + 1))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, steps=[1, 2, 5, 10]))
    ax.set(xlabel="j (first j samples)", ylabel="k (segments)")

    if n <= ANNOTATE_MAX_N if annotate is None else annotate:
        _write_cell_values(ax, dp, image)
    return image


def _write_cell_values(ax, dp, image) -> None:
    """Write every dp value in its cell, in a font small enough to fit."""
    texts = [["∞" if np.isinf(v) else f"{v:.3g}" for v in row] for row in dp]
    longest = max(len(t) for row in texts for t in row)
    width, height = _size_px(ax)                        # 1 px at 100 dpi = 0.72 points
    size = max(5.0, min(13.0, 0.72 * width / dp.shape[1] / (0.62 * longest),
                        0.55 * 0.72 * height / dp.shape[0]))
    for k, row in enumerate(texts):
        for j, text in enumerate(row):
            if np.isinf(dp[k, j]):
                color = "#a9a4b3"
            else:
                r, g, b = image.cmap(image.norm(dp[k, j]))[:3]
                color = INK if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "white"
            ax.text(j, k, text, ha="center", va="center", fontsize=size, color=color, zorder=8)


def plot_backtrack(ax, dp, trace, step=None):
    """Backtrack path on top of plot_dp_table: steps trace[0..step], or all of them for step=None.

    Each step goes from cell (k, j) to cell (k-1, i), where it came from. The last step drawn
    is crimson, the earlier ones are ink. Small tables get outlined cells and arrows; in long
    tables a cell is about one pixel wide, so dots and a line are used instead.
    step=-1 means "nothing traced yet": only the start cell (K, n) is marked.

    Returns the list of artists, so a caller can remove them and draw another step.
    """
    if step is None:
        step = len(trace) - 1
    if not -1 <= step < len(trace):
        raise ValueError(f"step must be between -1 and {len(trace) - 1}, got {step}")
    small = np.asarray(dp).shape[1] - 1 <= ANNOTATE_MAX_N
    artists = []

    def halo(width):
        return [patheffects.withStroke(linewidth=width, foreground=PAPER)]

    def mark(k, j, current):
        color, z = (DP_RED, 7) if current else (INK, 6)
        if small:
            lw = 3.0 if current else 1.8
            artists.append(ax.add_patch(Rectangle(
                (j - 0.5, k - 0.5), 1, 1, fill=False, edgecolor=color, lw=lw, zorder=z,
                clip_on=False, path_effects=halo(lw + 3))))
        else:
            artists.extend(ax.plot([j], [k], "o", ms=11 if current else 8, mfc=color, mec=PAPER,
                                   mew=2, zorder=z + 1, clip_on=False))

    if step == -1:
        mark(trace[0][0], trace[0][1], True)
        return artists

    for s, (k, j, i) in enumerate(trace[: step + 1]):
        current = s == step
        color = DP_RED if current else INK
        mark(k, j, current)
        mark(k - 1, i, current)
        if small:
            # The arrow stays near the border between the two rows, clear of the numbers.
            artists.append(ax.annotate(
                "", xy=(i, k - 1 + 0.28), xytext=(j, k - 0.28), zorder=9, annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=16, color=color,
                                lw=2.6 if current else 1.6, shrinkA=0, shrinkB=0,
                                path_effects=halo(5 if current else 4))))
        else:
            artists += ax.plot([j, i], [k, k - 1], color=color, lw=2.6 if current else 1.8,
                               zorder=6, clip_on=False, path_effects=halo(5))
    return artists


def plot_candidates(ax, dp, cost, k, j, min_len=1):
    """Why does dp[k][j] have its value? Draws dp[k-1][i] + cost(i, j) for every allowed i.

    The lowest point is the value stored in the table, and its i is stored in parent[k][j].
    Uses the same x range as plot_dp_table, so the two can be stacked.
    """
    dp = np.asarray(dp, dtype=float)
    n = dp.shape[1] - 1
    _clean(ax)
    ax.set_xlim(-0.5, n + 0.5)

    if k == 0 or np.isinf(dp[k, j]):
        if k == 0 and j == 0:
            reason = "No samples, no segments: this is where every path starts."
        elif k == 0:
            reason = f"{j} sample{'s' * (j > 1)} cannot be covered by 0 segments."
        else:
            reason = (f"{j} sample{'s' * (j != 1)} cannot be cut into {k} segment{'s' * (k > 1)} "
                      f"of at least {min_len}.")
        ax.set_title(f"dp[{k}][{j}] = {'0' if k == j == 0 else '∞'}", loc="left", color=INK, size=13)
        ax.text(0.0, 0.5, reason, transform=ax.transAxes, color=MUTED, fontsize=12, va="center")
        ax.set_axis_off()
        return
    ax.set_axis_on()

    i = np.arange((k - 1) * min_len, (0 if k == 1 else j - min_len) + 1)
    total = dp[k - 1, i] + cost.cost_many(i, j)
    best = int(np.argmin(total))
    ax.set_title(f"Why is dp[{k}][{j}] = {format_cost(total[best])}?", loc="left", color=INK, size=13)
    ax.set_title("cost for each previous cut i", loc="right", color=MUTED, size=10)
    few = i.size <= MARKER_MAX_N
    ax.plot(i, total, color=INK, lw=1.5, marker="o" if few else None, ms=5, zorder=3)
    ax.plot(i[best], total[best], "o", color=DP_RED, ms=11, mec=PAPER, mew=2, zorder=5, clip_on=False)
    right = i[best] < 0.8 * n
    note = "i = 0, the only choice" if k == 1 else f"cheapest: i = {i[best]}"
    ax.annotate(note, (i[best], total[best]), xytext=(12 if right else -12, 0),
                textcoords="offset points", ha="left" if right else "right", va="center",
                color=DP_RED, fontsize=12, zorder=6,
                path_effects=[patheffects.withStroke(linewidth=4, foreground=PAPER)])
    low, high = float(total.min()), float(total.max())
    pad = 0.12 * ((high - low) or 1.0)
    ax.set_ylim(low - pad, high + pad)
    if i.size == 1:
        ax.set_yticks([])                   # one point: its value is already in the title
    else:
        ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_formatter(_cost_ticks())
    ax.grid(axis="y", color=GRID_MAJOR, lw=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True, steps=[1, 2, 5, 10]))


# ----------------------------------------------------------------------------------------
# All possible cuts
# ----------------------------------------------------------------------------------------
def landscape(cost, boundaries, min_len: int = 1):
    """K = 3: the total cost for every pair of cuts (a, b), on a grid of about 56 x 56 pairs.

        total = cost(0, a) + cost(a, b) + cost(b, n)

    Returns (a_values, b_values, total). Pairs that break min_len are NaN. The DP's own cuts are
    always on the grid, so the lowest value is exactly the DP's total cost.
    """
    _, best_a, best_b, n = boundaries

    def positions(low, high, include):
        points = np.linspace(low, high, min(LANDSCAPE_POINTS, high - low + 1)).astype(int)
        return np.unique(np.append(points, include))

    a_values = positions(min_len, n - 2 * min_len, best_a)
    b_values = positions(2 * min_len, n - min_len, best_b)
    total = np.full((a_values.size, b_values.size), np.nan)
    for row, a in enumerate(a_values):
        for col, b in enumerate(b_values):
            if b - a >= min_len:
                total[row, col] = cost.cost(0, a) + cost.cost(a, b) + cost.cost(b, n)
    return a_values, b_values, total


def plot_landscape(ax, cost, boundaries, min_len: int = 1, show_best=True):
    """K = 3: landscape() as a 3D surface. The DP's answer is its lowest point.

    ax needs projection="3d".
    """
    first, second, total = landscape(cost, boundaries, min_len)
    low, high = float(np.nanmin(total)), float(np.nanmax(total))
    span = (high - low) or 1.0
    floor = low - 0.22 * span
    rows, cols = np.meshgrid(first, second, indexing="ij")

    ax.set_facecolor("none")
    ax.computed_zorder = False              # keep the marker in front of the surface
    if min(total.shape) >= 2:
        ax.plot_surface(rows, cols, total, cmap=COST_CMAP, vmin=low, vmax=high,
                        rstride=1, cstride=1, linewidth=0.25, edgecolor=(1, 1, 1, 0.35), zorder=3)
        if high > low:                      # contour lines on the floor, like a map
            ax.contour(rows, cols, np.ma.masked_invalid(total), levels=np.linspace(low, high, 11)[1:-1],
                       zdir="z", offset=floor, colors="#e8485f", linewidths=0.8, zorder=1)
    else:
        ax.scatter(rows, cols, total, color=DP_RED, zorder=3)
    if show_best:
        _, b1, b2, _ = boundaries
        top = high + 0.30 * span
        ax.plot([b1, b1], [b2, b2], [floor, top], color=DP_RED, lw=1.8, zorder=8)
        ax.plot([b1], [b2], [low], "o", color=DP_RED, ms=10, mec=PAPER, mew=2, zorder=9)
        ax.text(b1, b2, top + 0.04 * span, f"DP: {b1}, {b2}", color=DP_RED, fontsize=12,
                ha="center", va="bottom", zorder=10,
                path_effects=[patheffects.withStroke(linewidth=5, foreground=PAPER)])

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis.line.set_color(GRID_MAJOR)
        axis._axinfo["grid"].update(color=GRID_MAJOR, linewidth=0.6)
        axis._axinfo["tick"].update(inward_factor=0, outward_factor=0)
        axis.set_major_locator(MaxNLocator(4, integer=axis is not ax.zaxis))
        axis.label.set(color=MUTED, size=10)
    ax.zaxis.set_major_formatter(_cost_ticks())
    ax.tick_params(labelsize=9, labelcolor=MUTED, pad=0)
    ax.set_zlim(floor, high + 0.15 * span)
    ax.set(xlabel="cut 1", ylabel="cut 2", zlabel="total cost")
    ax.view_init(elev=30, azim=-58)
    ax.set_box_aspect((1, 1, 0.78), zoom=1.05)


def plot_cost_by_k(ax, totals, K: int) -> None:
    """Total cost for k = 1, 2, ... segments (totals[0] is k = 1), with the current K marked."""
    ks = np.arange(1, len(totals) + 1)
    _clean(ax)
    ax.plot(ks, totals, color=INK, lw=1.8, marker="o", ms=9, mec=PAPER, mew=2, zorder=3)
    ax.plot(K, totals[K - 1], "o", color=DP_RED, ms=14, mec=PAPER, mew=2, zorder=4)
    ax.annotate(f"K = {K}: {format_cost(totals[K - 1])}", (K, totals[K - 1]), xytext=(12, 12),
                textcoords="offset points", color=DP_RED, fontsize=12, zorder=5,
                path_effects=[patheffects.withStroke(linewidth=4, foreground=PAPER)])
    ax.grid(axis="y", color=GRID_MAJOR, lw=0.8)
    ax.margins(0.10, 0.14)
    ax.set_xlim(0.6, len(totals) + (0.9 if len(totals) > 1 else 0.4))
    ax.xaxis.set_major_locator(MaxNLocator(10, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(_cost_ticks())
    ax.set(xlabel="number of segments K", ylabel="total cost")


# ----------------------------------------------------------------------------------------
# Whole-page figure (Save figure button and demo)
# ----------------------------------------------------------------------------------------
def summary_figure(x, result, cost, kind, min_len=1, true_boundaries=None, step=None, title=""):
    """One page with the signal, the dp table with its path and, for K = 3, the 3D surface."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    use_paper_style()
    fig = Figure(figsize=(12, 7), dpi=100, facecolor=PAPER)
    FigureCanvasAgg(fig)                    # draws to memory, never opens a window
    wide = 0.50 if result.K == 3 else 0.85
    fig.text(0.06, 0.945, title, color=INK, fontsize=16)

    highlight = None
    if step is not None and step >= 0:
        _, j, i = result.trace[step]
        highlight = (i, j)
    plot_segmentation(fig.add_axes([0.06, 0.53, 0.91, 0.36]), x, result.boundaries,
                      true_boundaries, highlight=highlight, kind=kind)
    ax_table = fig.add_axes([0.06, 0.09, wide, 0.32])
    plot_dp_table(ax_table, result.dp, cax=fig.add_axes([0.07 + wide, 0.09, 0.008, 0.32]))
    plot_backtrack(ax_table, result.dp, result.trace, step=step)
    ax_table.set_title("DP table and backtracking path", loc="left", color=INK, size=13)
    if result.K == 3:
        ax_3d = fig.add_axes([0.62, 0.02, 0.36, 0.46], projection="3d")
        plot_landscape(ax_3d, cost, result.boundaries, min_len)
    return fig


def _demo() -> None:
    """Write results/plot_demo.png: tiny8 with K = 3 and the full backtracking path."""
    from pathlib import Path

    from costs import make_cost
    from dp_segmenter import segment
    from experiments import make_test_signal

    x, true_b = make_test_signal("tiny8")
    cost = make_cost(x, "sse")
    result = segment(x, 3, cost)
    out = Path(__file__).resolve().parent / "results" / "plot_demo.png"
    out.parent.mkdir(exist_ok=True)
    summary_figure(x, result, cost, "sse", 1, true_b,
                   title=f"tiny8: K = 3, cost = sse, total = {result.total_cost:.3g}").savefig(out)
    print(f"boundaries {result.boundaries}, total {result.total_cost:.4g}; wrote {out}")


if __name__ == "__main__":
    _demo()

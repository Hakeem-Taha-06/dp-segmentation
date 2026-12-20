"""Plot helpers shared by the GUI and the report. Owner: Person 4.

Every function draws on the axes it is given and never opens a window, so the same code
serves the GUI, the report figures and the slides.

    plot_segmentation   the signal, with one coloured span per segment
    plot_dp_table       the dp table as a heatmap
    plot_backtrack      the path followed by backtracking, drawn on top of the table

Colours: segment k always uses segment_color(k). The current backtracking step uses the
colour of its segment too, so the table and the signal plot can be read together.

Run ``python plotting.py`` to write results/plot_demo.png (tiny8, K = 3) without the GUI.
"""
from __future__ import annotations

import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from common import segments_from_boundaries

__all__ = ["plot_segmentation", "plot_dp_table", "plot_backtrack", "segment_color"]

# Colour-blind-safe order: neighbouring colours stay distinguishable. Cycled when K > 8.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK = "#191919"
SIGNAL_COLOR = "#4a4a4a"
FOUND_COLOR = "#dc3c3d"
INF_COLOR = "#e3e3e3"
# One hue, light to dark: a darker cell is a more expensive one.
TABLE_CMAP = LinearSegmentedColormap.from_list("dp_cost", ["#cce3fd", "#6aabf1", "#1757ac"])

MARKER_MAX_N = 60       # show individual samples as dots up to this length
ANNOTATE_MAX_N = 20     # write the numbers inside the dp cells up to this length
CLIP_PERCENTILE = 95    # the colour scale stops here; larger values share the darkest colour


def segment_color(k: int) -> str:
    """Colour of the k-th segment (1-based, as in the contract)."""
    return PALETTE[(k - 1) % len(PALETTE)]


def _darker(color: str, factor: float = 0.65) -> tuple[float, ...]:
    return tuple(factor * c for c in to_rgb(color))


# ----------------------------------------------------------------------------------------
# Signal
# ----------------------------------------------------------------------------------------
def plot_segmentation(ax, x, boundaries, true_boundaries=None, highlight=None):
    """Signal with coloured spans, segment means and boundary lines (true boundaries dashed).

    highlight=(i, j) draws the span of x[i:j] stronger and outlined.

    A boundary b separates samples b-1 and b, so its line is drawn at b - 0.5. With the x
    limits used here, that line sits exactly above column j = b of plot_dp_table when the two
    axes have the same width.
    """
    x = np.asarray(x, dtype=float)
    n = x.size

    ax.plot(np.arange(n), x, color=SIGNAL_COLOR, lw=0.9, zorder=3,
            marker="o" if n <= MARKER_MAX_N else None, ms=5)

    for k, (a, b) in enumerate(segments_from_boundaries(boundaries), start=1):
        color = segment_color(k)
        ax.axvspan(a - 0.5, b - 0.5, facecolor=color, alpha=0.22, lw=0, zorder=1)
        mean = x[a:b].mean()
        ax.plot([a - 0.5, b - 0.5], [mean, mean], color=_darker(color), lw=2.5, zorder=4)
        if highlight is not None and tuple(highlight) == (a, b):
            ax.axvspan(a - 0.5, b - 0.5, facecolor=color, alpha=0.35, lw=0, zorder=1)
            ax.axvspan(a - 0.5, b - 0.5, facecolor="none", edgecolor=_darker(color), lw=5, zorder=4.5)

    for b in boundaries[1:-1]:
        ax.axvline(b - 0.5, color=FOUND_COLOR, lw=2.2, zorder=5)
    for b in (true_boundaries or [])[1:-1]:
        ax.axvline(b - 0.5, color="black", lw=1.4, ls=(0, (5, 4)), zorder=7)

    handles = [Line2D([], [], color=SIGNAL_COLOR, lw=1.2, label="signal"),
               Line2D([], [], color="#777777", lw=2.5, label="segment mean")]
    if len(boundaries) > 2:
        handles.append(Line2D([], [], color=FOUND_COLOR, lw=2.2, label="found boundary"))
    if true_boundaries is not None and len(true_boundaries) > 2:
        handles.append(Line2D([], [], color="black", lw=1.4, ls=(0, (5, 4)), label="true boundary"))

    # Leave empty room above the data, so the legend never covers it.
    low, high = float(x.min()), float(x.max())
    span = (high - low) or 1.0
    ax.set_ylim(low - 0.08 * span, high + 0.32 * span)
    ax.set_xlim(-1, n)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True, steps=[1, 2, 5, 10]))
    ax.legend(handles=handles, loc="upper center", ncol=len(handles), framealpha=1.0,
              borderaxespad=0.3).set_zorder(10)
    ax.set(xlabel="sample", ylabel="amplitude")


# ----------------------------------------------------------------------------------------
# DP table
# ----------------------------------------------------------------------------------------
def plot_dp_table(ax, dp, annotate=None, cax=None):
    """DP table heatmap (k = 0 on top) with impossible (inf) cells in light grey. Returns the image.

    annotate=None writes the numbers inside the cells when n <= 20; True / False forces it.
    cax: axes for the colourbar. When redrawing, pass the same (cleared) cax every time;
    without it each call adds a new colourbar (reachable as image.colorbar).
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
    cmap = TABLE_CMAP.copy()
    cmap.set_bad(INF_COLOR)
    image = ax.imshow(table, cmap=cmap, norm=Normalize(low, high), aspect="auto",
                      interpolation="nearest", origin="upper")

    extend = "max" if top > high else "neither"     # arrow tip = "larger values exist"
    where = {"cax": cax} if cax is not None else {"ax": ax}
    ax.figure.colorbar(image, extend=extend, label="dp[k][j] (best cost)", **where)

    if n <= ANNOTATE_MAX_N:
        ax.set_xticks(range(n + 1))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True, steps=[1, 2, 5, 10]))
    if K <= 10:
        ax.set_yticks(range(K + 1))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=10, integer=True, steps=[1, 2, 5, 10]))
    ax.set(xlabel="j (first j samples)", ylabel="k (segments used)")

    if annotate is None:
        annotate = n <= ANNOTATE_MAX_N
    if annotate:
        _write_cell_values(ax, dp, image)
    return image


def _write_cell_values(ax, dp, image) -> None:
    """Write every dp value in its cell, in a font small enough to fit."""
    texts = [["∞" if np.isinf(v) else f"{v:.3g}" for v in row] for row in dp]
    longest = max(len(t) for row in texts for t in row)
    box = ax.get_window_extent()
    to_points = 72.0 / ax.figure.dpi
    cell_w = box.width * to_points / dp.shape[1]
    cell_h = box.height * to_points / dp.shape[0]
    size = max(5.0, min(11.0, cell_w / (0.68 * longest), 0.6 * cell_h))
    for k, row in enumerate(texts):
        for j, text in enumerate(row):
            if np.isinf(dp[k, j]):
                color = "#777777"
            else:
                r, g, b = image.cmap(image.norm(dp[k, j]))[:3]
                color = INK if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white"
            ax.text(j, k, text, ha="center", va="center", fontsize=size, color=color, zorder=8)


# ----------------------------------------------------------------------------------------
# Backtracking path
# ----------------------------------------------------------------------------------------
def plot_backtrack(ax, dp, trace, step=None):
    """Backtrack path on top of plot_dp_table: steps trace[0..step], or all of them for step=None.

    Each step (k, j, i) outlines cell (k, j) and the cell it came from, (k-1, i), and joins them
    with an arrow. The last step drawn is thicker and uses the colour of its segment.
    step=-1 means "nothing traced yet": only the start cell (K, n) is outlined.

    Returns the list of artists, so a caller can remove them and draw another step.
    """
    if step is None:
        step = len(trace) - 1
    if not -1 <= step < len(trace):
        raise ValueError(f"step must be between -1 and {len(trace) - 1}, got {step}")
    columns = np.asarray(dp).shape[1]
    # In a long table one cell is about a pixel wide, so outlines get a visible minimum width.
    width = max(1.0, 0.008 * columns)
    artists = []

    def outline(k, j, color, lw, zorder):
        box = Rectangle((j - width / 2, k - 0.5), width, 1, fill=False, edgecolor=color,
                        lw=lw, zorder=zorder, clip_on=False)
        if color != INK:
            box.set_path_effects([patheffects.withStroke(linewidth=lw + 2.5, foreground=INK)])
        artists.append(ax.add_patch(box))

    if step == -1:
        k, j, _ = trace[0]
        outline(k, j, segment_color(k), 3, 6)
        return artists

    for s, (k, j, i) in enumerate(trace[: step + 1]):
        current = s == step
        color = segment_color(k) if current else INK
        lw = 3.0 if current else 1.8
        zorder = 6 if current else 5
        outline(k, j, color, lw, zorder)
        outline(k - 1, i, color, lw, zorder)
        # The arrow stays near the border between the two rows, clear of the numbers.
        effects = [patheffects.withStroke(linewidth=lw + 2, foreground=INK)] if current else []
        artists.append(ax.annotate(
            "", xy=(i, k - 1 + 0.28), xytext=(j, k - 0.28), zorder=zorder + 1, annotation_clip=False,
            arrowprops=dict(arrowstyle="-|>", mutation_scale=16, color=color, lw=lw,
                            shrinkA=0, shrinkB=0, path_effects=effects)))
    return artists


def _demo() -> None:
    """Write results/plot_demo.png: tiny8 with K = 3, signal + table + full path."""
    from pathlib import Path

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from costs import make_cost
    from dp_segmenter import segment
    from experiments import make_test_signal

    x, true_b = make_test_signal("tiny8")
    result = segment(x, 3, make_cost(x, "sse"))

    fig = Figure(figsize=(9, 6.5), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)                        # draws to memory, never opens a window
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 0.025])
    ax_signal, ax_table = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    plot_segmentation(ax_signal, x, result.boundaries, true_b)
    ax_signal.set_title(f"tiny8: K = 3, cost = sse, total = {result.total_cost:.3g}")
    plot_dp_table(ax_table, result.dp, cax=fig.add_subplot(grid[1, 1]))
    plot_backtrack(ax_table, result.dp, result.trace)
    ax_table.set_title("DP table and backtracking path")

    out = Path(__file__).resolve().parent / "results" / "plot_demo.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"boundaries {result.boundaries}, total {result.total_cost:.4g}; wrote {out}")


if __name__ == "__main__":
    _demo()

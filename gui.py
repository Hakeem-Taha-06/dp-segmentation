"""The window: run the segmentation, follow it step by step, and try to beat it.

It only collects input and shows output. The numbers come from costs.py and dp_segmenter.py,
the pictures from plotting.py. What you can do besides pressing Run:

    point at the dp table       see every candidate behind that cell, and its split on the signal
    Play                        watch the table fill, then the backtracking
    arrows of the K box         other values of K at once (one run holds them all)
    Beat the DP                 drag your own cuts and compare their cost with the optimum
    drag the 3D surface         turn it (K = 3 only: two cuts and their total cost)

The signal is always on top. The tabs below it show one picture at a time.

Any error in a button, key or mouse handler ends up in on_error, which shows a dialog and
keeps the window usable.

Run with:  python gui.py
"""
from __future__ import annotations

import sys
import time
import tkinter as tk
import traceback
import warnings
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

import data_loader
from common import SegmentationResult
from costs import COST_KINDS, make_cost
from dp_segmenter import format_table, format_trace, segment
from experiments import SIGNAL_KINDS, SUGGESTED, boundary_error, make_test_signal
from plotting import (DP_RED, GRID_MAJOR, GRID_MINOR, INK, MUTED, PAPER, PEN_BLUE, format_cost,
                      mark_segment, plot_backtrack, plot_candidates, plot_cost_by_k, plot_dp_table,
                      plot_landscape, plot_segmentation, summary_figure, use_paper_style)

MAX_K = 20                  # more rows than this make the table unreadable
EXTRA_K = 6                 # every run goes at least this far, so the K box can move without a new run
MAX_FILE_SAMPLES = 2000     # longer files are downsampled
WARN_N = 3000               # ask before running on more samples than this
TABLE_TEXT_MAX_N = 20       # print the dp table as text up to this length
FRAME_MS = 30               # time between animation frames
STEP_MS = 1100              # time per backtracking step while playing
DISABLED = "#b9b4c2"

READABLE_NAMES = {
    "eeg_seizure": "EEG: seizure",
    "ecg_rate_step": "ECG: heart-rate step",
    "three_regime": "Three mean levels",
    "eeg_with_artifact": "EEG: seizure + artifact",
    "tiny6": "Tiny, 6 samples",
    "tiny8": "Tiny, 8 samples",
}
COST_NAMES = {"sse": "sse (level)", "gauss_var": "gauss_var (spread)"}


# ----------------------------------------------------------------------------------------
# Input and small calculations
# ----------------------------------------------------------------------------------------
def load_file(path: str):
    """Return (x, note). note says how a long signal was shortened, or is "" if it was not."""
    try:
        x = data_loader.load_signal(path)
    except NotImplementedError:                 # simple fallback until data_loader is finished
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")     # numpy warns about empty files; we raise below
            # utf-8-sig also accepts the invisible marker Excel puts at the start of a CSV.
            x = np.loadtxt(path, delimiter=",", ndmin=1, encoding="utf-8-sig")
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("the file contains no samples")
    if x.ndim != 1:
        raise ValueError(f"the file must have one column, got a table of shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("the file contains NaN or inf values")

    original = x.size
    if original <= MAX_FILE_SAMPLES:
        return x, ""
    try:
        x = np.asarray(data_loader.downsample(x, MAX_FILE_SAMPLES), dtype=float)
    except NotImplementedError:
        x = x[:: -(-original // MAX_FILE_SAMPLES)]      # keep every m-th sample, m rounded up
    return x, f"downsampled from {original} to {x.size} samples"


def read_number(text: str, name: str, kind: type):
    """Convert the text of an input box, with an error message that names the box."""
    try:
        return kind(text.strip())
    except ValueError:
        wanted = "a whole number" if kind is int else "a number"
        raise ValueError(f"{name} must be {wanted}, got {text!r}") from None


def best_cuts(parent, k: int, j: int) -> list[int]:
    """Boundaries [0, ..., j] of the best split of the first j samples into k segments."""
    cuts = [j]
    for row in range(k, 0, -1):
        cuts.append(int(parent[row, cuts[-1]]))
    return cuts[::-1]


def result_for_k(full: SegmentationResult, k: int) -> SegmentationResult:
    """The answer for a smaller K, read from a run with a larger one (rows do not depend on K)."""
    cuts = best_cuts(full.parent, k, full.n)
    trace = [(row, cuts[row], cuts[row - 1]) for row in range(k, 0, -1)]
    return SegmentationResult(cuts, float(full.dp[k, full.n]), full.dp[: k + 1],
                              full.parent[: k + 1], trace)


def total_cost(cost, boundaries: list[int]) -> float:
    return float(sum(cost.cost(a, b) for a, b in zip(boundaries, boundaries[1:])))


# ----------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------
class PlotView:
    """One Matplotlib figure inside the window.

    margins = (left, right, top, bottom) around the axes, in pixels at 100 % screen scaling.
    Artists in `moving` are drawn over a saved copy of the picture (blitting), so dragging and
    animation only redraw them and not the whole figure.
    """

    def __init__(self, app, parent, margins, projection=None) -> None:
        self.app, self.margins = app, margins
        self.figure = Figure(figsize=(3, 1.5), dpi=100, facecolor=PAPER)
        self.ax = self.figure.add_subplot(projection=projection)
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.widget = self.canvas.get_tk_widget()
        self.widget.configure(highlightthickness=0, background=PAPER)
        self.moving: list = []
        self.saved = None
        self.connect("resize_event", lambda event: self.place())
        self.connect("draw_event", lambda event: self._save_picture())

    def connect(self, name: str, handler) -> None:
        """Connect a Matplotlib event so that errors reach the app's error dialog."""
        def guarded(event):
            try:
                handler(event)
            except Exception:
                self.app.on_error(*sys.exc_info())
        self.canvas.mpl_connect(name, guarded)

    def size(self) -> tuple[float, float]:
        ratio = self.canvas.device_pixel_ratio
        return self.figure.bbox.width / ratio, self.figure.bbox.height / ratio

    def place(self) -> None:
        """Give the axes fixed margins, whatever the window size is."""
        width, height = self.size()
        left, right, top, bottom = self.margins
        self.ax.set_position([left / width, bottom / height,
                              max(width - left - right, 20) / width,
                              max(height - top - bottom, 20) / height])

    def set_moving(self, *artists) -> None:
        for artist in artists:
            artist.set_animated(True)           # leaves it out of normal drawing
        self.moving = sorted(artists, key=lambda artist: artist.get_zorder())

    def _draw_moving(self) -> None:
        for artist in self.moving:
            if artist.get_visible():
                artist.axes.draw_artist(artist)

    def _save_picture(self) -> None:
        self.saved = self.canvas.copy_from_bbox(self.figure.bbox)
        self._draw_moving()

    def refresh(self) -> None:
        """Redraw only the moving artists."""
        if self.saved is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self.saved)
        self._draw_moving()
        self.canvas.blit(self.figure.bbox)

    def redraw(self) -> None:
        """Redraw the whole figure as soon as the window is idle."""
        self.saved = None
        self.canvas.draw_idle()


# ----------------------------------------------------------------------------------------
# Window
# ----------------------------------------------------------------------------------------
class SegmentationApp:
    """The main window.

    Everything on screen belongs to one finished run: x, true_boundaries, kind, min_len, cost,
    full (the run itself, possibly with extra rows) and result (its answer for the chosen K).
    A failed run changes none of them.
    step counts the backtracking steps shown: 0 = none, K = all.
    user_cuts is None, or the boundaries [0, ..., n] drawn by the user. While hide_dp is True
    the DP's cuts are kept off the screen.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.preset: str | None = SIGNAL_KINDS[0]   # None when a file is loaded
        self.file_signal: np.ndarray | None = None
        self.file_note = ""
        self.x = self.true_boundaries = self.cost = self.full = self.result = None
        self.kind, self.min_len = COST_KINDS[0], 1
        self.step = 0
        self.path: list = []                # artists of the backtracking path on the table
        self.segment_mark: list = []        # artists that mark the current segment on the signal
        self.trace_first_line = 1           # line of the text panel where format_trace starts
        self.user_cuts: list[int] | None = None
        self.hide_dp = False
        self.dragged: int | None = None     # index in user_cuts of the cut being dragged
        self.hovered: tuple[int, int] | None = None
        self.filling = False                # playing, first part: the table is being filled
        self.play_job = self.resize_job = None      # timers that are running, if any

        root.title("Optimal EEG/ECG segmentation (dynamic programming)")
        root.report_callback_exception = self.on_error
        root.configure(background=PAPER)
        self.scale = root.winfo_fpixels("1i") / 96
        px = self._px
        width = min(px(1480), root.winfo_screenwidth() - px(40))
        height = min(px(900), root.winfo_screenheight() - px(90))
        root.geometry(f"{width}x{height}+{px(10)}+{px(5)}")
        root.minsize(px(1200), px(700))
        use_paper_style()
        self._set_style()

        self.tab = tk.StringVar(value="table")
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_main()
        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, style="Quiet.TLabel").grid(
            row=1, column=0, columnspan=2, sticky="ew", padx=px(18), pady=(0, px(6)))

        root.bind("<Left>", lambda event: self._on_key(lambda: self.go_to_step(self.step - 1)))
        root.bind("<Right>", lambda event: self._on_key(lambda: self.go_to_step(self.step + 1)))
        root.bind("<space>", lambda event: self._on_key(self.play))
        root.bind("<Return>", lambda event: self.run())
        self.signal_box.current(0)
        self.choose_preset()

    def _px(self, value: float) -> int:
        """Pixels at 100 % scaling -> pixels on this screen."""
        return int(round(value * self.scale))

    # ---- look ------------------------------------------------------------------------------
    def _set_style(self) -> None:
        families = set(tkfont.families())

        def first(*names, default):
            fallback = tkfont.nametofont(default).actual("family")
            return next((name for name in names if name in families), fallback)

        family = first("Bahnschrift", "DIN Alternate", "Roboto Condensed", default="TkDefaultFont")
        mono = first("Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", default="TkFixedFont")
        self.font = tkfont.Font(family=family, size=11)
        self.small_font = tkfont.Font(family=family, size=10)
        self.big_font = tkfont.Font(family=family, size=26)
        self.mono_font = tkfont.Font(family=mono, size=10)
        self.mono_bold = tkfont.Font(family=mono, size=10, weight="bold")

        px = self._px
        style = ttk.Style(self.root)
        style.theme_use("clam")             # the built-in theme that obeys colours on every system
        style.configure(".", background=PAPER, foreground=INK, font=self.font, borderwidth=0,
                        focuscolor=GRID_MAJOR)
        style.configure("Quiet.TLabel", foreground=MUTED, font=self.small_font)
        style.configure("Dp.TLabel", foreground=DP_RED, font=self.big_font)
        style.configure("You.TLabel", foreground=PEN_BLUE, font=self.big_font)
        for name in ("TCombobox", "TSpinbox"):
            style.configure(name, fieldbackground=PAPER, background=PAPER, bordercolor=GRID_MAJOR,
                            lightcolor=PAPER, darkcolor=PAPER, arrowcolor=INK, borderwidth=1,
                            padding=px(4), arrowsize=px(12), insertcolor=INK)
            style.map(name, fieldbackground=[("disabled", PAPER), ("readonly", PAPER)],
                      foreground=[("disabled", DISABLED)], arrowcolor=[("disabled", DISABLED)],
                      bordercolor=[("focus", INK)], background=[("active", GRID_MINOR)])
        style.configure("TCombobox", selectbackground=PAPER, selectforeground=INK)
        style.configure("TSpinbox", selectbackground=INK, selectforeground=PAPER)
        for option, value in (("background", PAPER), ("foreground", INK), ("selectBackground", INK),
                              ("selectForeground", PAPER), ("font", self.font)):
            self.root.option_add(f"*TCombobox*Listbox.{option}", value)

        def button(name, text, back, hover, border):
            style.configure(name, foreground=text, background=back, bordercolor=border,
                            lightcolor=back, darkcolor=back, borderwidth=1, relief="solid",
                            anchor="center", padding=(px(10), px(6)))
            style.map(name, background=[("disabled", PAPER), ("active", hover)],
                      lightcolor=[("disabled", PAPER), ("active", hover)],
                      darkcolor=[("disabled", PAPER), ("active", hover)],
                      foreground=[("disabled", DISABLED)], bordercolor=[("disabled", "#ece8ee")])

        button("TButton", INK, PAPER, GRID_MINOR, GRID_MAJOR)
        button("Run.TButton", "white", DP_RED, "#a80a30", DP_RED)
        button("You.TButton", "white", PEN_BLUE, "#0d3aa0", PEN_BLUE)
        # Radio buttons without the round indicator: the chosen one is crimson.
        style.layout("Choice.TRadiobutton", [("Radiobutton.padding", {
            "sticky": "nswe", "children": [("Radiobutton.label", {"sticky": "nswe"})]})])
        style.configure("Choice.TRadiobutton", foreground=MUTED, padding=(0, px(3)))
        style.map("Choice.TRadiobutton", background=[("active", PAPER)],
                  foreground=[("selected", DP_RED), ("active", INK)])
        style.configure("TScrollbar", background=GRID_MAJOR, troughcolor=PAPER, bordercolor=PAPER,
                        lightcolor=GRID_MAJOR, darkcolor=GRID_MAJOR, arrowcolor=INK)
        style.map("TScrollbar", background=[("disabled", PAPER)], lightcolor=[("disabled", PAPER)],
                  darkcolor=[("disabled", PAPER)], arrowcolor=[("disabled", DISABLED)])

    # ---- building the window ---------------------------------------------------------------
    def _build_sidebar(self) -> None:
        px = self._px
        bar = ttk.Frame(self.root, padding=(px(18), px(12), px(6), px(8)))
        bar.grid(row=0, column=0, sticky="ns")
        bar.columnconfigure((0, 1), weight=1, uniform="half")

        self.noise_var = tk.StringVar(value="1.0")
        self.seed_var = tk.StringVar(value="0")
        self.k_var = tk.StringVar(value="3")
        self.cost_var = tk.StringVar(value=COST_KINDS[0])
        self.min_len_var = tk.StringVar(value="1")

        def label(row, text, column=0, span=1, parent=bar):
            ttk.Label(parent, text=text, style="Quiet.TLabel").grid(
                row=row, column=column, columnspan=span, sticky="w", pady=(px(12), px(2)))

        def spinbox(parent, row, column, variable, low, high, increment=1):
            box = ttk.Spinbox(parent, textvariable=variable, from_=low, to=high, increment=increment,
                              width=7, font=self.font)
            box.grid(row=row, column=column, sticky="ew", padx=(0, px(6)) if column == 0 else 0)
            return box

        def button(parent, row, column, text, command, span=1, style="TButton", pady=0):
            widget = ttk.Button(parent, text=text, command=command, style=style, width=1)
            widget.grid(row=row, column=column, columnspan=span, sticky="ew", pady=pady,
                        padx=(0, px(6)) if span == 1 and column == 0 else 0)
            return widget

        label(0, "Signal")
        names = [READABLE_NAMES.get(kind, kind) for kind in SIGNAL_KINDS]
        self.signal_box = ttk.Combobox(bar, values=names, state="readonly", width=23, font=self.font)
        self.signal_box.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.signal_box.bind("<<ComboboxSelected>>", lambda event: self.choose_preset())
        label(2, "Cost")
        for row, kind in enumerate(COST_KINDS, start=3):
            ttk.Radiobutton(bar, text=COST_NAMES.get(kind, kind), value=kind, variable=self.cost_var,
                            style="Choice.TRadiobutton", command=self.run).grid(
                row=row, column=0, columnspan=2, sticky="w")
        label(6, "Segments K")
        self.k_box = spinbox(bar, 7, 0, self.k_var, 1, MAX_K)
        self.k_box.configure(command=self._on_k_arrow)
        self.run_button = button(bar, 7, 1, "Run", self.run, style="Run.TButton")

        # The rest is needed less often, so it starts closed.
        self.more_button = button(bar, 8, 0, "More settings", self._toggle_more, span=2, pady=(px(16), 0))
        self.more = more = ttk.Frame(bar)
        self.more.grid(row=9, column=0, columnspan=2, sticky="ew")
        more.columnconfigure((0, 1), weight=1, uniform="half")
        label(0, "Noise ×", parent=more)
        label(0, "Seed", column=1, parent=more)
        self.noise_box = spinbox(more, 1, 0, self.noise_var, 0.0, 10.0, 0.5)
        self.seed_box = spinbox(more, 1, 1, self.seed_var, 0, 9999)
        label(2, "Shortest segment (min_len)", parent=more, span=2)
        self.min_len_box = spinbox(more, 3, 0, self.min_len_var, 1, 1)
        self.load_button = button(more, 4, 0, "Load file…", self.choose_file, span=2, pady=(px(12), px(6)))
        self.save_button = button(more, 5, 0, "Save figure…", self.save_figure, span=2)
        self.more.grid_remove()

    def _toggle_more(self) -> None:
        is_open = bool(self.more.grid_info())
        if is_open:
            self.more.grid_remove()
        else:
            self.more.grid()
        self.more_button.configure(text="More settings" if is_open else "Fewer settings")

    def _build_main(self) -> None:
        px = self._px
        main = ttk.Frame(self.root)
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=5, uniform="rows")      # the signal
        main.rowconfigure(3, weight=6, uniform="rows")      # the page of the chosen tab

        head = ttk.Frame(main, padding=(px(52), px(8), px(18), 0))
        head.grid(row=0, column=0, sticky="ew")
        head.columnconfigure(4, weight=1)
        gap = (px(8), px(28))
        self.dp_number = ttk.Label(head, style="Dp.TLabel")
        self.dp_number.grid(row=0, column=0)
        ttk.Label(head, text="lowest cost (DP)", style="Quiet.TLabel").grid(row=0, column=1, padx=gap)
        self.user_number = ttk.Label(head, style="You.TLabel")
        self.user_number.grid(row=0, column=2)
        self.user_caption = ttk.Label(head, style="Quiet.TLabel")
        self.user_caption.grid(row=0, column=3, padx=gap)
        self.message = ttk.Label(head, anchor="w")
        self.message.grid(row=0, column=4, sticky="ew")
        self.challenge_button = ttk.Button(head, style="You.TButton", width=15,
                                           command=self.next_challenge_phase)
        self.challenge_button.grid(row=0, column=5)

        # The same left and right margins everywhere, so that sample j of the signal, column j of the
        # table and i = j in the plot under it are on one vertical line.
        left, right = 52, 92
        self.signal_view = PlotView(self, main, (left, right, 26, 28))
        self.signal_view.widget.grid(row=1, column=0, sticky="nsew")
        self.signal_view.connect("button_press_event", self._on_signal_press)
        self.signal_view.connect("motion_notify_event", self._on_signal_motion)
        self.signal_view.connect("button_release_event", self._on_signal_release)
        self.signal_view.widget.bind("<Configure>", self._on_resize, add="+")

        self._build_tab_row(main)

        table_page = ttk.Frame(main)
        table_page.columnconfigure(0, weight=1)
        table_page.rowconfigure((0, 1), weight=1, uniform="table")
        self.table_view = PlotView(self, table_page, (left, right, 10, 40))
        self.table_view.widget.grid(row=0, column=0, sticky="nsew")
        self.colorbar_ax = self.table_view.figure.add_subplot()
        self.table_view.connect("resize_event", lambda event: self._place_colorbar())
        self.table_view.connect("motion_notify_event", self._on_table_motion)
        self.table_view.connect("figure_leave_event", lambda event: self.point_at(None))
        self.why_view = PlotView(self, table_page, (left, right, 30, 24))
        self.why_view.widget.grid(row=1, column=0, sticky="nsew")

        self.cuts_view = PlotView(self, main, (left, right, 8, 22), projection="3d")
        self.cuts_text = self.cuts_view.figure.text(0.05, 0.95, "", color=MUTED, fontsize=11, va="top",
                                                    linespacing=1.6)
        self.k_view = PlotView(self, main, (70, right, 16, 44))
        self.k_view.connect("button_press_event", self._on_k_plot_press)
        self.pages = {"table": table_page, "cuts": self.cuts_view.widget, "k": self.k_view.widget,
                      "steps": self._build_text_page(main)}
        for name, page in self.pages.items():
            page.grid(row=3, column=0, sticky="nsew", padx=(px(left), 0) if name == "steps" else 0)
        self._show_tab()

    def _build_tab_row(self, main) -> None:
        """Between the signal and the page: the tabs on the left, the backtracking on the right."""
        px = self._px
        row = ttk.Frame(main, padding=(px(52), px(6), px(18), px(4)))
        row.grid(row=2, column=0, sticky="ew")
        for value, text in (("table", "DP table"), ("cuts", "All cuts in 3D"), ("k", "Cost by K"),
                            ("steps", "Numbers")):
            ttk.Radiobutton(row, text=text, value=value, variable=self.tab, command=self._show_tab,
                            style="Choice.TRadiobutton").pack(side="left", padx=(0, px(20)))

        def button(text, command):
            widget = ttk.Button(row, text=text, command=command, width=8)
            widget.pack(side="right", padx=(px(6), 0))
            return widget

        # Packed from the right, so the last one ends up on the left.
        self.all_button = button("Show all", lambda: self.go_to_step(self.result.K))
        self.next_button = button("Next", lambda: self.go_to_step(self.step + 1))
        self.previous_button = button("Previous", lambda: self.go_to_step(self.step - 1))
        self.play_button = button("Play", self.play)
        self.step_label = ttk.Label(row, style="Quiet.TLabel")
        self.step_label.pack(side="right", padx=(0, px(6)))

    def _build_text_page(self, parent):
        frame = ttk.Frame(parent)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.text = tk.Text(frame, width=10, height=4, wrap="none", font=self.mono_font, background=PAPER,
                            foreground=INK, relief="flat", highlightthickness=0, state="disabled",
                            spacing1=self._px(1), spacing3=self._px(1))
        self.text.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=self.text.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=self.text.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.text.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.text.tag_configure("current", font=self.mono_bold, background=DP_RED, foreground="white")
        return frame

    def _place_colorbar(self) -> None:
        box, width = self.table_view.ax.get_position(), self.table_view.size()[0]
        self.colorbar_ax.set_position([box.x1 + 10 / width, box.y0, 8 / width, box.height])

    def _show_steps_page(self) -> None:
        """Make sure a page that shows the backtracking is open: the table or the numbers."""
        if self.tab.get() not in ("table", "steps"):
            self.tab.set("table")
            self._show_tab()

    def _show_tab(self) -> None:
        tk.Misc.tkraise(self.pages[self.tab.get()])
        self._draw_tab()

    def _draw_tab(self) -> None:
        """Draw the 3D or the cost plot if its tab is open. Hidden, they wait until it is chosen."""
        if self.result is not None and self.tab.get() == "cuts":
            self._draw_all_cuts()
        elif self.result is not None and self.tab.get() == "k":
            self._draw_cost_by_k()

    def _on_resize(self, event) -> None:
        """The paper grid and the table's font depend on the size, so redraw when resizing stops."""
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(150, self._redraw_after_resize)

    def _redraw_after_resize(self) -> None:
        self.resize_job = None
        if self.result is not None and self.play_job is None:
            self._draw_table()
            self._draw_signal()
            self._draw_step()

    # ---- choosing a signal -----------------------------------------------------------------
    def choose_preset(self) -> None:
        """Switch to the preset selected in the dropdown, with its suggested settings, and run it."""
        self.preset = SIGNAL_KINDS[self.signal_box.current()]
        self.file_signal, self.file_note = None, ""
        for box in (self.noise_box, self.seed_box):
            box.configure(state="normal")
        K, kind, min_len = SUGGESTED[self.preset]
        self.k_var.set(str(K))
        self.cost_var.set(kind)
        self.min_len_var.set(str(min_len))
        self.run()

    def choose_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Load a one-column signal",
            filetypes=[("CSV or text", "*.csv *.txt"), ("All files", "*.*")])
        if path:
            self.open_file(path)

    def open_file(self, path: str) -> None:
        """Load a file and run it. If the file is bad, the previous signal stays in place."""
        x, note = load_file(path)
        self.file_signal, self.file_note, self.preset = x, note, None
        self.signal_box.set(f"File: {Path(path).name}")
        for box in (self.noise_box, self.seed_box):
            box.configure(state="disabled")
        # Start from settings that are valid for this length; the user can change them.
        K = min(3, x.size)
        self.k_var.set(str(K))
        self.min_len_var.set("5" if self.cost_var.get() == "gauss_var" and 5 * K <= x.size else "1")
        self.run()

    def _current_signal(self):
        """Return (x, true_boundaries) for the controls as they are now."""
        if self.preset is None:
            return self.file_signal, None
        noise = read_number(self.noise_var.get(), "Noise", float)
        seed = read_number(self.seed_var.get(), "Seed", int)
        if noise < 0 or seed < 0:
            raise ValueError("Noise and Seed must not be negative")
        return make_test_signal(self.preset, noise=noise, seed=seed)

    # ---- running ---------------------------------------------------------------------------
    def run(self) -> None:
        """Read the controls, segment the signal and show the result."""
        self._stop_playing()
        K = read_number(self.k_var.get(), "K", int)
        min_len = read_number(self.min_len_var.get(), "min_len", int)
        kind = self.cost_var.get()
        x, true_boundaries = self._current_signal()
        n = x.size
        if MAX_K < K <= n:                          # K > n is reported by segment()
            raise ValueError(f"K = {K} is too large for this window; use at most {MAX_K}")
        if n > WARN_N and not messagebox.askokcancel(
                "Long signal", f"The signal has {n} samples, so this may take a while. Continue?",
                parent=self.root):
            return
        # A few extra rows cost little and give the K box and the "Cost by K" plot their data.
        # Invalid values go to segment() unchanged, so its error names what the user typed.
        rows = max(K, min(EXTRA_K, n // min_len)) if K >= 1 and 1 <= min_len and K * min_len <= n else K

        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            start = time.perf_counter()
            cost = make_cost(x, kind)
            full = segment(x, rows, cost, min_len=min_len)
            seconds = time.perf_counter() - start
        finally:
            self.root.configure(cursor="")

        self.x, self.true_boundaries, self.kind, self.min_len = x, true_boundaries, kind, min_len
        self.cost, self.full = cost, full
        self.k_box.configure(to=min(MAX_K, n))
        self.min_len_box.configure(to=n)
        self.status.set(f"{n} samples, up to {rows} segments solved in {seconds:.2f} s"
                        + (f"  ({self.file_note})" if self.file_note else "")
                        + ".")
        self._show_k(K)
        self.signal_view.widget.focus_set()         # so the keys reach the stepper

    def _on_k_arrow(self) -> None:
        """The small arrows of the K box: show that K at once if the last run already holds it."""
        K = read_number(self.k_var.get(), "K", int)
        if self.full is not None and 1 <= K <= self.full.K:
            self.choose_k(K)
        else:
            self.run()

    def choose_k(self, K: int) -> None:
        """Show another K from the run we already have. No new DP is needed."""
        self._stop_playing()
        self.k_var.set(str(K))
        self._show_k(K)

    def _show_k(self, K: int) -> None:
        self.result = result_for_k(self.full, K)
        self.user_cuts, self.hide_dp = None, False
        self._show_everything()

    def _show_everything(self) -> None:
        """Redraw all panels for the current result, starting at step 0."""
        self.step = 0
        self.dragged = self.hovered = None
        self._draw_table()
        self._draw_signal()
        self._draw_tab()
        self._write_report()
        self._draw_step()
        self.text.yview_moveto(0)
        self._update_header()

    # ---- drawing ---------------------------------------------------------------------------
    def _draw_table(self) -> None:
        view, ax = self.table_view, self.table_view.ax
        view.place()
        self._place_colorbar()
        ax.clear()
        self.colorbar_ax.clear()
        self.colorbar_ax.set_axes_locator(None)     # otherwise every redraw makes the bar shorter
        plot_dp_table(ax, self.result.dp, cax=self.colorbar_ax)
        self.path = []
        # The covers hide the part of the table that is not filled yet while playing.
        self.covers = [ax.add_patch(Rectangle((0, 0), 0, 0, facecolor=PAPER, zorder=20, visible=False))
                       for _ in range(2)]
        self.cell_marker = ax.add_patch(Rectangle((0, 0), 0, 0, fill=False, edgecolor=INK, lw=2.5,
                                                  zorder=21, visible=False, clip_on=False))
        view.set_moving(*self.covers, self.cell_marker)
        view.redraw()

    def _draw_signal(self, show_found: bool = True) -> None:
        view, ax = self.signal_view, self.signal_view.ax
        view.place()
        ax.clear()
        # The true cuts would give the answer away during the challenge.
        plot_segmentation(ax, self.x, self.result.boundaries,
                          None if self.hide_dp else self.true_boundaries, kind=self.kind,
                          show_found=show_found and not self.hide_dp)
        self.segment_mark = []

        above = ax.get_xaxis_transform()        # x in samples, y from 0 (bottom) to 1 (top)
        self.veil = ax.add_patch(Rectangle((0, 0), 1, 1, transform=above, facecolor=PAPER, alpha=0.85,
                                           zorder=20, visible=False))
        # The bar along the bottom shows the best split behind a dp cell.
        self.split_bar, = ax.plot([], [], transform=above, color=INK, lw=9, solid_capstyle="butt",
                                  zorder=21, visible=False)
        self.split_text = ax.text(0, 0.22, "", transform=above, color=INK, fontsize=11, zorder=22,
                                  va="bottom", visible=False,
                                  bbox=dict(facecolor=PAPER, edgecolor="none", pad=2))
        self.user_lines, = ax.plot([], [], transform=above, color=PEN_BLUE, lw=2.2, zorder=24)
        self.user_grips, = ax.plot([], [], transform=above, color=PEN_BLUE, lw=0, marker="v", ms=15,
                                   mec=PAPER, mew=1.5, zorder=25, clip_on=False)
        self.user_labels = [ax.text(0, 0.80, "", transform=above, color=PEN_BLUE, fontsize=13, zorder=25,
                                    ha="right", path_effects=[withStroke(linewidth=4, foreground=PAPER)]) for _ in range(self.result.K - 1)]
        self.signal_overlays = [self.veil, self.split_bar, self.split_text, self.user_lines,
                                self.user_grips, *self.user_labels]
        view.set_moving(*self.signal_overlays)
        self._place_user_cuts()
        view.redraw()

    def _draw_all_cuts(self) -> None:
        """The 3D surface. It needs exactly two cuts, so it exists for K = 3 only."""
        view, ax = self.cuts_view, self.cuts_view.ax
        ax.clear()
        ax.set_visible(self.result.K == 3)
        view.set_moving()
        if self.result.K == 3:
            self.cuts_text.set_text("Each point is one pair of cuts.\nHeight = total cost.\nDrag to turn.")
            plot_landscape(ax, self.cost, self.result.boundaries, self.min_len, not self.hide_dp)
            self.user_dot, = ax.plot([0, 0], [0, 0], [0, 0], "o-", color=PEN_BLUE, ms=11, mec=PAPER,
                                     mew=2, lw=1.8, markevery=[0], zorder=12)
            view.set_moving(self.user_dot)
            self._place_user_dot()
        else:
            self.cuts_text.set_text("The 3D view needs exactly two cuts. Choose K = 3 to see it.")
        view.redraw()

    def _draw_cost_by_k(self) -> None:
        self.k_view.ax.clear()
        plot_cost_by_k(self.k_view.ax, self.full.dp[1:, self.full.n], self.result.K)
        self.k_view.redraw()

    def _draw_why(self, cell: tuple[int, int] | None) -> None:
        """Explain one dp cell in the panel under the table. None = no cell is chosen."""
        ax = self.why_view.ax
        self.why_view.place()
        ax.clear()
        if cell is None or self.hide_dp:            # the cheapest i would be one of the DP's cuts
            hint = ("Hidden until you reveal the DP." if self.hide_dp else "" if self.filling
                    else "Point at a cell to see where its value comes from.")
            ax.set_axis_off()
            ax.text(0, 0.8, hint, color=MUTED, fontsize=12, transform=ax.transAxes)
        else:
            plot_candidates(ax, self.result.dp, self.cost, *cell, self.min_len)
        self.why_view.redraw()

    def _step_cell(self) -> tuple[int, int] | None:
        """The dp cell where the arrow of the current step starts (None before the first step)."""
        return self.result.trace[self.step - 1][:2] if self.step > 0 else None

    # ---- backtracking stepper --------------------------------------------------------------
    def go_to_step(self, step: int) -> None:
        """Show the first `step` backtracking steps (0..K)."""
        if self.result is None or self.hide_dp:
            return
        self._stop_playing()
        self._show_steps_page()
        self._set_step(step)

    def _set_step(self, step: int) -> None:
        self.step = max(0, min(step, self.result.K))
        self._draw_step()

    def _draw_step(self) -> None:
        """Draw the current step: its path on the table, its segment on the signal, its reason."""
        self._remove_step_artists()
        if not self.hide_dp:
            # plot_backtrack counts from 0 and takes -1 for "nothing traced yet".
            self.path = plot_backtrack(
                self.table_view.ax, self.result.dp, self.result.trace, step=self.step - 1)
        if self.step > 0:
            _, j, i = self.result.trace[self.step - 1]
            label = f"{j - i} sample{'s' * (j - i > 1)}, cost {format_cost(self.cost.cost(i, j))}"
            self.segment_mark = mark_segment(self.signal_view.ax, i, j, label)
        self._refresh_step()
        self._draw_why(self._step_cell())
        self._mark_text_line()
        self._update_stepper()

    def _remove_step_artists(self) -> None:
        for artist in self.path + self.segment_mark:
            artist.remove()
        self.path, self.segment_mark = [], []

    def _refresh_step(self) -> None:
        self.table_view.set_moving(*self.path, *self.covers, self.cell_marker)
        self.table_view.refresh()
        self.signal_view.set_moving(*self.segment_mark, *self.signal_overlays)
        self.signal_view.refresh()

    def _update_stepper(self) -> None:
        K, playing = self.result.K, self.play_job is not None

        def enable(button, condition):
            button.configure(state="normal" if condition and not self.hide_dp else "disabled")

        self.step_label.configure(text="Filling the table" if self.filling
                                  else f"Step {self.step} of {K}")
        self.play_button.configure(text="Stop" if playing else "Play")
        enable(self.play_button, True)
        enable(self.previous_button, self.step > 0)
        enable(self.next_button, self.step < K)
        enable(self.all_button, self.step < K)

    # ---- playing the algorithm -------------------------------------------------------------
    def play(self) -> None:
        """Fill the table cell by cell, then backtrack. Pressing the button again stops it."""
        if self.result is None or self.hide_dp:
            return
        if self.play_job is not None:
            self._stop_playing()
            return
        self.point_at(None)
        self.tab.set("table")
        self._show_tab()
        self.step, self.filling = 0, True
        self._remove_step_artists()
        self._draw_why(None)
        self._draw_signal(show_found=False)
        self._refresh_step()
        self.play_seconds = min(1.6 * self.result.K, 7.0)
        self.play_start = time.perf_counter()
        self.play_job = self.root.after(FRAME_MS, self._fill_frame)
        self._update_stepper()

    def _fill_frame(self) -> None:
        K, n, L = self.result.K, self.result.n, self.min_len
        rows_done = (time.perf_counter() - self.play_start) / self.play_seconds * K
        if rows_done >= K:
            self.filling = False
            self._uncover()
            self.play_job = self.root.after(STEP_MS, self._step_frame)
            self._draw_signal()
            self._draw_step()
            return
        k = int(rows_done) + 1
        j = k * L + int((rows_done % 1) * (n - k * L + 1))
        rest_of_row, rows_below = self.covers
        rest_of_row.set_bounds(j + 0.5, k - 0.5, n - j, 1)
        rows_below.set_bounds(-0.5, k + 0.5, n + 1, K - k)
        for cover in self.covers:
            cover.set_visible(True)
        self._mark_cell((k, j))
        self._show_split((k, j))
        self.play_job = self.root.after(FRAME_MS, self._fill_frame)

    def _step_frame(self) -> None:
        more = self.step + 1 < self.result.K
        self.play_job = self.root.after(STEP_MS, self._step_frame) if more else None
        self._set_step(self.step + 1)

    def _uncover(self) -> None:
        for cover in self.covers:
            cover.set_visible(False)
        self._mark_cell(None)
        self._show_split(None)

    def _stop_playing(self) -> None:
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
            self.play_job, self.filling = None, False
            self._uncover()
            self._draw_signal()
            self._draw_step()

    # ---- pointing at the table -------------------------------------------------------------
    def _on_table_motion(self, event) -> None:
        if event.inaxes is not self.table_view.ax:
            self.point_at(None)
            return
        self.point_at((min(max(round(event.ydata), 0), self.result.K),
                       min(max(round(event.xdata), 0), self.result.n)))

    def point_at(self, cell: tuple[int, int] | None) -> None:
        """Explain the dp cell (k, j), or go back to the cell of the current step for None."""
        if self.result is None or self.hide_dp or self.play_job is not None or cell == self.hovered:
            return
        self.hovered = cell
        self._mark_cell(cell)
        self._show_split(cell)
        self._draw_why(cell or self._step_cell())

    def _mark_cell(self, cell: tuple[int, int] | None) -> None:
        self.cell_marker.set_visible(cell is not None)
        if cell is not None:
            k, j = cell
            width = max(1.0, 0.008 * self.result.n)     # still visible when a cell is one pixel wide
            self.cell_marker.set_bounds(j - width / 2, k - 0.5, width, 1)
        self.table_view.refresh()

    def _show_split(self, cell: tuple[int, int] | None) -> None:
        """Show the best split of the first j samples into k segments along the signal."""
        show = cell is not None and cell[0] > 0 and bool(np.isfinite(self.result.dp[cell]))
        for artist in (self.veil, self.split_bar, self.split_text):
            artist.set_visible(show)
        if show:
            (k, j), n = cell, self.result.n
            cuts = best_cuts(self.result.parent, k, j)
            gap = 0.002 * n
            xs = [v for a, b in zip(cuts, cuts[1:]) for v in (a - 0.5 + gap, b - 0.5 - gap, np.nan)]
            self.split_bar.set_data(xs, [0.045] * len(xs))
            self.veil.set_bounds(j - 0.5, 0, n - j + 0.5, 1)
            right = j < 0.6 * n
            self.split_text.set_text(f"first {j} samples, best split into {k}: "
                                     f"cost {format_cost(self.result.dp[cell])}")
            self.split_text.set(x=j - 0.5 + (4 if right else -4) * gap, ha="left" if right else "right")
        self.signal_view.refresh()

    # ---- beat the DP -----------------------------------------------------------------------
    def next_challenge_phase(self) -> None:
        """The blue button: start (hide the DP, give even cuts), then reveal the DP, then clear."""
        if self.result is None:
            return
        self._stop_playing()
        if self.user_cuts is None:
            K, n = self.result.K, self.result.n
            if K == 1:
                raise ValueError("K = 1 has no cuts to place. Choose a larger K first.")
            self.user_cuts, self.hide_dp = [k * n // K for k in range(K + 1)], True
            if K == 3:                          # the blue dot moves on the surface with the cuts
                self.tab.set("cuts")
                self._show_tab()
        elif self.hide_dp:
            self.hide_dp = False
        else:
            self.user_cuts = None
        self._show_everything()

    def _near_user_cut(self, event) -> int | None:
        """Index of the user's cut within 12 px of the mouse, or None."""
        if self.user_cuts is None:
            return None
        to_pixels = self.signal_view.ax.transData.transform
        distance = {c: abs(to_pixels((self.user_cuts[c] - 0.5, 0))[0] - event.x)
                    for c in range(1, len(self.user_cuts) - 1)}
        nearest = min(distance, key=distance.get)
        return nearest if distance[nearest] <= 12 * self.signal_view.canvas.device_pixel_ratio else None

    def _on_signal_press(self, event) -> None:
        if event.button == 1:
            self.dragged = self._near_user_cut(event)

    def _on_signal_release(self, event) -> None:
        self.dragged = None

    def _on_signal_motion(self, event) -> None:
        if self.dragged is None:
            near = self._near_user_cut(event) is not None
            self.signal_view.widget.configure(cursor="sb_h_double_arrow" if near else "")
            return
        # Works outside the axes too, so a fast drag does not lose the cut.
        position = self.signal_view.ax.transData.inverted().transform((event.x, event.y))[0]
        self.move_user_cut(self.dragged, round(position + 0.5))

    def move_user_cut(self, index: int, boundary: int) -> None:
        """Move one of the user's cuts, keeping every segment at least min_len long."""
        cuts = self.user_cuts
        boundary = int(min(max(boundary, cuts[index - 1] + self.min_len), cuts[index + 1] - self.min_len))
        if boundary == cuts[index]:
            return
        cuts[index] = boundary
        self._place_user_cuts()
        self.signal_view.refresh()
        if self.tab.get() == "cuts":
            self._place_user_dot()
            self.cuts_view.refresh()
        self._update_header()

    def _place_user_cuts(self) -> None:
        inner = self.user_cuts[1:-1] if self.user_cuts else []
        xs = np.array([b - 0.5 for b in inner])
        self.user_lines.set_data(np.repeat(xs, 3), np.tile([0.0, 1.0, np.nan], xs.size))
        self.user_grips.set_data(xs, np.ones(xs.size))
        for text, b in zip(self.user_labels, inner):
            text.set_text(str(b))
            text.set_x(b - 0.5 - 0.006 * self.x.size)

    def _place_user_dot(self) -> None:
        """Put the user's two cuts on the 3D surface (K = 3)."""
        if self.result.K == 3 and self.tab.get() == "cuts":
            self.user_dot.set_visible(self.user_cuts is not None)
            if self.user_cuts is not None:
                _, a, b, _ = self.user_cuts
                floor = self.cuts_view.ax.get_zlim()[0]
                self.user_dot.set_data_3d([a, a], [b, b], [total_cost(self.cost, self.user_cuts), floor])

    # ---- texts -----------------------------------------------------------------------------
    def _update_header(self) -> None:
        best, cuts = self.result.total_cost, self.result.boundaries
        if self.user_cuts is None:
            mine, caption, button = "", "", "Beat the DP"
            inner = cuts[1:-1]
            if not inner:
                message = "One segment, no cuts."
            elif len(inner) <= 6:
                message = f"Cut{'s' * (len(inner) > 1)} at {', '.join(map(str, inner))}."
            else:
                message = f"{len(inner)} cuts."
            if inner and self.true_boundaries:
                miss = boundary_error(cuts, self.true_boundaries)
                message += (" Every true cut is found exactly." if miss == 0
                            else f" On average {miss:.1f} samples from the true cuts.")
        else:
            value = total_cost(self.cost, self.user_cuts)
            mine, caption, gap = format_cost(value), "cost of your cuts", value - best
            if self.hide_dp:
                message, button = "Drag the blue cuts to lower your cost.", "Reveal the DP"
            elif gap <= 1e-9 * max(1.0, abs(best)):
                message, button = "You matched the optimum. Nothing can be lower.", "Clear my cuts"
            else:
                message, button = f"You are {format_cost(gap)} above the optimum.", "Clear my cuts"
        self.dp_number.configure(text="?" if self.hide_dp else format_cost(best))
        self.user_number.configure(text=mine)
        self.user_caption.configure(text=caption)
        self.message.configure(text=message)
        self.challenge_button.configure(text=button)

    def _write_report(self) -> None:
        r = self.result
        lines = [f"K = {r.K}, cost = {self.kind}, min_len = {self.min_len}",
                 f"Total cost: {r.total_cost:.6g}", f"Boundaries: {r.boundaries}", "",
                 f"{'segment':>7}{'start':>7}{'end':>7}{'length':>8}{'mean':>10}{'cost':>12}"]
        for k, (a, b) in enumerate(r.segments, start=1):
            lines.append(f"{k:>7}{a:>7}{b:>7}{b - a:>8}"
                         f"{self.x[a:b].mean():>10.4g}{self.cost.cost(a, b):>12.6g}")
        lines += ["x[start:end]: the sample at 'end' is not included", ""]
        self.trace_first_line = len(lines) + 1
        lines.append(format_trace(r))
        if r.n <= TABLE_TEXT_MAX_N:
            lines += ["", "DP table (* = on the backtracking path)", format_table(r)]
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", "Hidden until you reveal the DP." if self.hide_dp else "\n".join(lines))
        self.text.configure(state="disabled")

    def _mark_text_line(self) -> None:
        """Highlight the line of format_trace for this step (one heading line, then one per step)."""
        self.text.tag_remove("current", "1.0", "end")
        if not self.hide_dp:
            line = self.trace_first_line + self.step
            self.text.tag_add("current", f"{line}.0", f"{line}.end")
            self.text.see(f"{line}.0")

    # ---- other events ----------------------------------------------------------------------
    def _on_key(self, action) -> None:
        # Inside an input box or on a button, keys keep their normal meaning.
        focused = self.root.focus_get()
        if focused is None or focused.winfo_class() not in (
                "TSpinbox", "TCombobox", "TEntry", "TButton", "TRadiobutton"):
            action()

    def _on_k_plot_press(self, event) -> None:
        if self.full is not None and event.inaxes is self.k_view.ax:
            K = min(max(round(event.xdata), 1), self.full.K)
            if K != self.result.K:
                self.choose_k(K)

    def save_figure(self) -> None:
        if self.result is None:
            raise ValueError("there is no result to save yet: press Run first")
        if self.hide_dp:
            raise ValueError("the DP is still hidden: press Reveal the DP first")
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save figure", defaultextension=".png",
            initialfile="segmentation.png", filetypes=[("PNG image", "*.png")])
        if path:
            title = (f"Segmentation: K = {self.result.K}, cost = {self.kind}, "
                     f"total = {format_cost(self.result.total_cost)}")
            figure = summary_figure(
                self.x, self.result, self.cost, self.kind, self.min_len, self.true_boundaries,
                step=self.step - 1 if self.step > 0 else None, title=title)
            figure.savefig(path, dpi=200, format="png")
            self.status.set(f"Figure saved to {path}")

    def on_error(self, exc_type, exc, tb) -> None:
        """Tkinter calls this for every exception raised in a button, key or timer handler."""
        if issubclass(exc_type, (ValueError, OSError)):
            title, message = "Invalid input", str(exc)
        else:
            title, message = "Unexpected error", f"{exc_type.__name__}: {exc}"
            traceback.print_exception(exc_type, exc, tb, file=sys.stderr)
        self.status.set(f"Error: {message}")
        messagebox.showerror(title, message, parent=self.root)


def sharp_on_windows() -> None:
    """Stop Windows from stretching (and blurring) the window on scaled screens."""
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass                                # old Windows: the window is only less sharp


def launch() -> None:
    """Open the window and return when it is closed."""
    sharp_on_windows()
    root = tk.Tk()
    SegmentationApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch()

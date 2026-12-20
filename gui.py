"""Tkinter + Matplotlib GUI. Owner: Person 4.

Pick a preset signal or load a file, set K / cost / min_len, press Run, then step through the
backtracking with Previous / Next (or the Left / Right arrow keys).

The window only collects input and shows output: the numbers come from costs.make_cost and
dp_segmenter.segment, the pictures from plotting.py. Errors raised in any button or key handler
end up in _on_error, which shows a dialog and leaves the window usable.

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

import data_loader
from costs import COST_KINDS, make_cost
from dp_segmenter import format_table, format_trace, segment
from experiments import SIGNAL_KINDS, SUGGESTED, make_test_signal
from plotting import plot_backtrack, plot_dp_table, plot_segmentation

MAX_K = 20              # more rows than this make the table unreadable
MAX_FILE_SAMPLES = 2000     # longer files are downsampled
WARN_N = 3000           # ask before running on more samples than this
TABLE_TEXT_MAX_N = 20   # print the dp table as text up to this length

READABLE_NAMES = {
    "eeg_seizure": "EEG: seizure",
    "ecg_rate_step": "ECG: heart-rate step",
    "three_regime": "Three mean levels",
    "eeg_with_artifact": "EEG: seizure + artifact",
    "tiny6": "Tiny, 6 samples",
    "tiny8": "Tiny, 8 samples",
}


# ----------------------------------------------------------------------------------------
# File loading (uses data_loader when it is implemented, simple fallbacks until then)
# ----------------------------------------------------------------------------------------
def load_file(path: str):
    """Return (x, note). note says how a long signal was shortened, or is "" if it was not."""
    try:
        x = data_loader.load_signal(path)
    except NotImplementedError:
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


def _read_number(text: str, name: str, kind: type):
    """Convert the text of an input box, with an error message that names the box."""
    try:
        return kind(text.strip())
    except ValueError:
        wanted = "a whole number" if kind is int else "a number"
        raise ValueError(f"{name} must be {wanted}, got {text!r}") from None


# ----------------------------------------------------------------------------------------
# Window
# ----------------------------------------------------------------------------------------
class SegmentationApp:
    """The main window. `step` counts the backtracking steps shown: 0 = none, K = all."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.preset: str | None = None      # name from SIGNAL_KINDS, or None for a file
        self.x: np.ndarray | None = None
        self.true_boundaries: list[int] | None = None
        self.file_note = ""
        self.result = None                  # SegmentationResult of the last Run
        self.run_title = ""
        self.step = 0
        self.path_artists: list = []
        self.trace_first_line = 1           # line of the text panel where format_trace starts

        root.title("Optimal EEG/ECG segmentation (dynamic programming)")
        root.report_callback_exception = self._on_error
        width = min(1280, root.winfo_screenwidth() - 60)
        height = min(860, root.winfo_screenheight() - 100)
        root.geometry(f"{width}x{height}+20+10")
        root.minsize(900, 620)
        for name in ("TkDefaultFont", "TkTextFont", "TkFixedFont"):
            tkfont.nametofont(name).configure(size=10)

        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        self._build_controls()
        self._build_figure()
        self._build_stepper()
        self._build_text_panel()
        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, relief="sunken", anchor="w", padding=(6, 2)).grid(
            row=3, column=0, columnspan=2, sticky="ew")

        root.bind("<Left>", lambda event: self._on_arrow(-1))
        root.bind("<Right>", lambda event: self._on_arrow(+1))
        self.signal_box.current(0)
        self.choose_preset()

    # ---- building the window -----------------------------------------------------------
    def _build_controls(self) -> None:
        panel = ttk.Frame(self.root, padding=10)
        panel.grid(row=0, column=0, rowspan=2, sticky="ns")
        panel.columnconfigure(1, weight=1)

        ttk.Label(panel, text="Signal").grid(row=0, column=0, columnspan=2, sticky="w")
        names = [READABLE_NAMES.get(kind, kind) for kind in SIGNAL_KINDS]
        self.signal_box = ttk.Combobox(panel, values=names, state="readonly", width=24)
        self.signal_box.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 4))
        self.signal_box.bind("<<ComboboxSelected>>", lambda event: self.choose_preset())
        ttk.Button(panel, text="Load file…", command=self.choose_file).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(0, 12))

        self.noise_var = tk.StringVar(value="1.0")
        self.seed_var = tk.StringVar(value="0")
        self.k_var = tk.StringVar(value="3")
        self.cost_var = tk.StringVar(value=COST_KINDS[0])
        self.min_len_var = tk.StringVar(value="1")

        def add_row(row, label, widget):
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=3)
            widget.grid(row=row, column=1, sticky="ew", pady=3, padx=(8, 0))
            return widget

        def spinbox(variable, low, high, increment=1):
            return ttk.Spinbox(panel, textvariable=variable, from_=low, to=high,
                               increment=increment, width=8)

        self.noise_box = add_row(3, "Noise ×", spinbox(self.noise_var, 0.0, 10.0, 0.5))
        self.seed_box = add_row(4, "Seed", spinbox(self.seed_var, 0, 9999))
        ttk.Separator(panel).grid(row=5, column=0, columnspan=2, sticky="ew", pady=10)
        self.k_box = add_row(6, "Segments K", spinbox(self.k_var, 1, MAX_K))
        self.cost_box = add_row(7, "Cost", ttk.Combobox(
            panel, textvariable=self.cost_var, values=COST_KINDS, state="readonly", width=10))
        self.min_len_box = add_row(8, "min_len", spinbox(self.min_len_var, 1, 1))

        self.run_button = ttk.Button(panel, text="Run", command=self.run)
        self.run_button.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(14, 4), ipady=6)
        self.save_button = ttk.Button(panel, text="Save figure…", command=self.save_figure)
        self.save_button.grid(row=10, column=0, columnspan=2, sticky="ew")

    def _build_figure(self) -> None:
        self.figure = Figure(figsize=(9, 5), dpi=100, layout="constrained")
        # The colourbar has its own column, so both plots keep the same width and line up.
        grid = self.figure.add_gridspec(2, 2, width_ratios=[1, 0.02])
        self.ax_signal = self.figure.add_subplot(grid[0, 0])
        self.ax_table = self.figure.add_subplot(grid[1, 0])
        self.ax_colorbar = self.figure.add_subplot(grid[1, 1])
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.root)
        self.canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew")

    def _build_stepper(self) -> None:
        bar = ttk.Frame(self.root, padding=(0, 4))
        bar.grid(row=1, column=1)
        self.previous_button = ttk.Button(bar, text="◀ Previous", command=lambda: self.show_step(self.step - 1))
        self.step_label = ttk.Label(bar, width=14, anchor="center")
        self.next_button = ttk.Button(bar, text="Next ▶", command=lambda: self.show_step(self.step + 1))
        self.all_button = ttk.Button(bar, text="Show all", command=lambda: self.show_step(self.result.K))
        for widget in (self.previous_button, self.step_label, self.next_button, self.all_button):
            widget.pack(side="left", padx=4)

    def _build_text_panel(self) -> None:
        frame = ttk.Frame(self.root)
        frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=6, pady=(0, 4))
        frame.columnconfigure(0, weight=1)
        self.text = tk.Text(frame, height=10, wrap="none", font="TkFixedFont", state="disabled")
        self.text.grid(row=0, column=0, sticky="ew")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=self.text.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=self.text.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.text.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.bold_font = tkfont.nametofont("TkFixedFont").copy()
        self.bold_font.configure(weight="bold")
        self.text.tag_configure("current", font=self.bold_font, background="#ffe9a8")

    # ---- choosing a signal -------------------------------------------------------------
    def choose_preset(self) -> None:
        """Switch to the preset selected in the dropdown and fill in its suggested settings."""
        name = SIGNAL_KINDS[self.signal_box.current()]
        self.preset = name
        self.file_note = ""
        for box in (self.noise_box, self.seed_box):
            box.configure(state="normal")
        K, kind, min_len = SUGGESTED[name]
        self.k_var.set(str(K))
        self.cost_var.set(kind)
        self.min_len_var.set(str(min_len))
        self.x = None               # stays empty if the noise or seed box holds a bad value
        self._clear_result()
        self.x, self.true_boundaries = self._make_preset()
        self._show_preview()
        self.status.set(f"{READABLE_NAMES.get(name, name)}: n = {self.x.size} samples. Press Run.")

    def _make_preset(self):
        """Return (x, true_boundaries) of the current preset for the noise and seed in the boxes."""
        noise = _read_number(self.noise_var.get(), "Noise", float)
        seed = _read_number(self.seed_var.get(), "Seed", int)
        if noise < 0 or seed < 0:
            raise ValueError("Noise and Seed must not be negative")
        return make_test_signal(self.preset, noise=noise, seed=seed)

    def choose_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Load a one-column signal",
            filetypes=[("CSV or text", "*.csv *.txt"), ("All files", "*.*")])
        if path:
            self.open_file(path)

    def open_file(self, path: str) -> None:
        """Load a file as the current signal. On an error the previous signal stays in place."""
        x, note = load_file(path)
        self.x, self.file_note = x, note
        self.preset = None
        self.true_boundaries = None
        self.signal_box.set(f"File: {Path(path).name}")
        for box in (self.noise_box, self.seed_box):
            box.configure(state="disabled")
        # Start from settings that are valid for this length; the user can change them.
        K = min(3, x.size)
        self.k_var.set(str(K))
        self.min_len_var.set("5" if self.cost_var.get() == "gauss_var" and 5 * K <= x.size else "1")
        self._clear_result()
        self._show_preview()
        self.status.set(f"{Path(path).name}: n = {x.size} samples"
                        + (f" ({note})" if note else "") + ". Press Run.")

    def _show_preview(self) -> None:
        """Show the signal alone, before Run, and fit the spinbox limits to its length."""
        n = self.x.size
        self.k_box.configure(to=min(MAX_K, n))
        self.min_len_box.configure(to=n)
        self.ax_signal.plot(self.x, color="#4a4a4a", lw=0.9, marker="o" if n <= 60 else None)
        self.ax_signal.set(title="Signal", xlabel="sample", ylabel="amplitude")
        self.canvas.draw_idle()
        self.canvas.get_tk_widget().focus_set()     # so the arrow keys reach the stepper

    def _clear_result(self) -> None:
        self.result = None
        self.step = 0
        self.path_artists = []
        self.ax_signal.clear()
        self.ax_table.clear()
        self.ax_table.set_axis_off()
        self.ax_table.text(0.5, 0.5, "Press Run to fill the DP table", ha="center", va="center",
                           fontsize=12, color="#666666", transform=self.ax_table.transAxes)
        self.ax_colorbar.clear()
        self.ax_colorbar.set_axis_off()
        self._write_text("")
        self._update_stepper()
        self.canvas.draw_idle()

    # ---- running -----------------------------------------------------------------------
    def run(self) -> None:
        """Read the controls, segment the signal and show the result."""
        K = _read_number(self.k_var.get(), "K", int)
        min_len = _read_number(self.min_len_var.get(), "min_len", int)
        kind = self.cost_var.get()
        # Keep the new signal local until the run succeeds: after a failed run the window still
        # shows the previous result, which belongs to the previous signal.
        x, true_boundaries = self.x, self.true_boundaries
        if self.preset is not None:
            x, true_boundaries = self._make_preset()    # picks up a changed noise or seed
        n = x.size
        if MAX_K < K <= n:                          # K > n is reported by segment()
            raise ValueError(f"K = {K} is too large for this window; use at most {MAX_K}")
        if n > WARN_N and not messagebox.askokcancel(
                "Long signal", f"The signal has {n} samples, so this may take a while. Continue?",
                parent=self.root):
            return

        self.status.set("Running…")
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            start = time.perf_counter()
            cost = make_cost(x, kind)
            result = segment(x, K, cost, min_len=min_len)
            seconds = time.perf_counter() - start
        finally:
            self.root.configure(cursor="")

        self.x, self.true_boundaries, self.result = x, true_boundaries, result
        self.run_title = f"Segmentation: K = {K}, cost = {kind}, total = {result.total_cost:.6g}"
        self._write_report(cost)
        self._draw_table()
        self.show_step(0)
        self.text.yview_moveto(0)
        self.status.set(f"Done in {seconds:.2f} s. n = {n}, K = {K}, cost = {kind}, min_len = {min_len}"
                        + (f" ({self.file_note})" if self.file_note else "")
                        + ". Use Next / Previous or the arrow keys to follow the backtracking.")
        self.canvas.get_tk_widget().focus_set()

    def _draw_table(self) -> None:
        self.ax_table.clear()
        self.ax_colorbar.clear()
        self.ax_colorbar.set_axis_on()
        plot_dp_table(self.ax_table, self.result.dp, cax=self.ax_colorbar)
        self.ax_table.set_title("DP table and backtracking path")
        self.path_artists = []

    # ---- backtracking stepper ----------------------------------------------------------
    def show_step(self, step: int) -> None:
        """Show the first `step` backtracking steps (0..K) on the table, the signal and the text."""
        if self.result is None:
            return
        self.step = max(0, min(step, self.result.K))

        for artist in self.path_artists:
            artist.remove()
        # plot_backtrack counts from 0 and takes -1 for "nothing traced yet".
        self.path_artists = plot_backtrack(
            self.ax_table, self.result.dp, self.result.trace, step=self.step - 1)

        highlight = None
        if self.step > 0:
            _, j, i = self.result.trace[self.step - 1]
            highlight = (i, j)
        self.ax_signal.clear()
        plot_segmentation(self.ax_signal, self.x, self.result.boundaries,
                          self.true_boundaries, highlight=highlight)
        self.ax_signal.set_title(self.run_title)

        # format_trace prints one heading line and then one line per step.
        line = self.trace_first_line + self.step
        self.text.tag_remove("current", "1.0", "end")
        self.text.tag_add("current", f"{line}.0", f"{line}.end")
        self.text.see(f"{line}.0")
        self._update_stepper()
        self.canvas.draw_idle()

    def _update_stepper(self) -> None:
        K = self.result.K if self.result is not None else 0
        self.step_label.configure(text=f"Step {self.step} of {K}" if K else "Step –")
        self.previous_button.configure(state="normal" if self.step > 0 else "disabled")
        for button in (self.next_button, self.all_button):
            button.configure(state="normal" if self.step < K else "disabled")

    def _on_arrow(self, change: int) -> None:
        # Inside an input box the arrow keys must keep moving the text cursor.
        focused = self.root.focus_get()
        if focused is not None and focused.winfo_class() in ("TSpinbox", "TCombobox", "TEntry"):
            return
        self.show_step(self.step + change)

    # ---- text panel --------------------------------------------------------------------
    def _write_report(self, cost) -> None:
        r = self.result
        lines = [f"Total cost: {r.total_cost:.6g}", f"Boundaries: {r.boundaries}", "",
                 f"{'segment':>7} {'start':>7} {'end':>7} {'length':>7} {'mean':>12} {'cost':>12}"]
        for k, (a, b) in enumerate(r.segments, start=1):
            lines.append(f"{k:>7} {a:>7} {b:>7} {b - a:>7} "
                         f"{self.x[a:b].mean():>12.4g} {cost.cost(a, b):>12.6g}")
        lines += ["(a segment is x[start:end]: the sample at 'end' is not included)", ""]
        self.trace_first_line = len(lines) + 1
        lines.append(format_trace(r))
        if r.n <= TABLE_TEXT_MAX_N:
            lines += ["", "DP table (* = on the backtracking path)", format_table(r)]
        self._write_text("\n".join(lines))

    def _write_text(self, content: str) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        self.text.configure(state="disabled")

    # ---- saving and errors -------------------------------------------------------------
    def save_figure(self) -> None:
        if self.result is None:
            raise ValueError("there is no result to save yet: press Run first")
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save figure", defaultextension=".png",
            initialfile="segmentation.png", filetypes=[("PNG image", "*.png")])
        if path:
            self.figure.savefig(path, dpi=200, format="png")
            self.canvas.draw_idle()
            self.status.set(f"Figure saved to {path}")

    def _on_error(self, exc_type, exc, tb) -> None:
        """Tkinter calls this for every exception raised in a button or key handler."""
        if issubclass(exc_type, (ValueError, OSError)):
            title, message = "Invalid input", str(exc)
        else:
            title, message = "Unexpected error", f"{exc_type.__name__}: {exc}"
            traceback.print_exception(exc_type, exc, tb, file=sys.stderr)
        self.status.set(f"Error: {message}")
        messagebox.showerror(title, message, parent=self.root)


def launch() -> None:
    """Open the window and return when it is closed."""
    root = tk.Tk()
    SegmentationApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch()

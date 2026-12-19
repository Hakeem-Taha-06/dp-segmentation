"""Plot helpers shared by the GUI and the report. Owner: Person 4."""


def plot_segmentation(ax, x, boundaries, true_boundaries=None):
    """Signal with coloured spans and boundary lines (true boundaries dashed). TODO (Person 4)"""
    raise NotImplementedError


def plot_dp_table(ax, dp):
    """DP table heatmap with inf masked. TODO (Person 4)"""
    raise NotImplementedError


def plot_backtrack(ax, dp, trace, step=None):
    """Backtrack path drawn on the table, up to the given step. TODO (Person 4)"""
    raise NotImplementedError

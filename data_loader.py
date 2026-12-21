"""Signal loading: read a one-column CSV file, shorten long signals."""
import warnings
import numpy as np

def load_signal(path: str):
    """Load a one-column CSV/TXT into a 1-D float numpy array.

    Raise ValueError on empty, NaN or non-numeric input.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            x = np.loadtxt(path, delimiter=",", ndmin=1, encoding="utf-8-sig")
        except ValueError as exc:
            raise ValueError("file contains non-numeric data")
    
    x = np.asarray(x, dtype=float)

    if x.size == 0:
        raise ValueError("Empty File")
    if x.ndim != 1:
        raise ValueError("File Must be 1-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("File has NaN or infinites")
    return x

def downsample(x, max_n: int = 2000):
    """Reduce a long signal to at most max_n samples so the GUI stays responsive.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Signal not 1D")
    if len(x) <= max_n:
        return np.asarray(x, dtype=float)
    # otherwise, shorten x
    chunks = np.array_split(x, max_n)
    return np.array([chunk.mean() for chunk in chunks], dtype=float)


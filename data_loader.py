"""Signal loading. Owner: Person 1."""


def load_signal(path: str):
    """Load a one-column CSV/TXT into a 1-D float numpy array.

    Raise ValueError on empty, NaN or non-numeric input.
    TODO (Person 1)
    """
    raise NotImplementedError


def downsample(x, max_n: int = 2000):
    """Reduce a long signal to at most max_n samples so the GUI stays responsive.

    TODO (Person 1)
    """
    raise NotImplementedError

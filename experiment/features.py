"""Information controls; no torch and no access to targets or future samples."""

import numpy as np


def features(prefix_xy, scale, arm):
    xy = np.asarray(prefix_xy, dtype=np.float32) / np.asarray(scale, dtype=np.float32)
    if len(xy) == 0:
        raise ValueError("Empty observed prefix")
    if arm == "first_last":
        xy = xy[[0, -1]] if len(xy) > 1 else xy
    elif arm == "last":
        xy = xy[-1:]
    elif arm != "full":
        raise ValueError(arm)
    delta = np.vstack([np.zeros((1, 2), np.float32), np.diff(xy, axis=0)])
    progress = np.linspace(0, 1, len(xy), dtype=np.float32)
    if len(xy) == 1:
        progress[:] = 1  # Current-state marker, not eventual trip completion.
    return np.column_stack([xy, delta, progress]).astype(np.float32)


def time_prefix(xy, seconds, minutes, cap=200):
    """Independent raw-before-thinning implementation used in validation."""
    stop = next((i for i, t in enumerate(seconds) if t > minutes * 60), len(seconds))
    ids = (
        np.arange(stop)
        if stop <= cap
        else np.rint(np.linspace(0, stop - 1, cap)).astype(int)
    )
    return np.asarray(xy)[ids]

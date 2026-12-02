"""Dissolution rate: least-squares line with a free intercept, and its 95 % CI."""

import numpy as np
from scipy import stats


def fit_rate(time_min, loss, window=(10, 60)):
    """Fit ``loss = a + b * time`` over the time steps inside ``window``.

    Parameters
    ----------
    time_min : array_like
        Time of each step, in minutes.
    loss : array_like
        Rock loss at each step (any unit; the rate comes out in that unit per
        minute).
    window : tuple of float, optional
        Inclusive ``(start, end)`` in minutes.

    Returns
    -------
    dict
        ``rate`` (slope b), ``intercept``, ``ci95_low`` and ``ci95_high``
        (Student t with n - 2 degrees of freedom), ``stderr``, ``r2`` and
        ``n_points``.
    """
    t = np.asarray(time_min, dtype=np.float64)
    y = np.asarray(loss, dtype=np.float64)
    keep = (t >= window[0]) & (t <= window[1])
    t, y = t[keep], y[keep]
    n = len(t)
    if n < 3:
        raise ValueError(f"the fit needs at least 3 points in {window}, got {n}")
    fit = stats.linregress(t, y)
    residuals = y - (fit.intercept + fit.slope * t)
    stderr = np.sqrt((residuals ** 2).sum() / (n - 2) / ((t - t.mean()) ** 2).sum())
    half = stats.t.ppf(0.975, n - 2) * stderr
    return {
        "rate": float(fit.slope),
        "intercept": float(fit.intercept),
        "ci95_low": float(fit.slope - half),
        "ci95_high": float(fit.slope + half),
        "stderr": float(stderr),
        "r2": float(fit.rvalue ** 2),
        "n_points": int(n),
    }

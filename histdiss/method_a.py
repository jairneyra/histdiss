"""Method A: rock loss read directly from the grey-level histograms.

For each time step t, the fraction of voxels above the pore/rock threshold
is ``f_high(t)``, and the rock loss is

    L(t) = (f_high(0) - f_high(t)) / f_high(0)

The threshold is either recomputed on every scan ("per_scan") or taken from
the t = 0 histogram and kept fixed ("fixed_t0").
"""

import numpy as np

from histdiss.histogram import CRITERIA

MODES = ("per_scan", "fixed_t0")


def rock_fraction(counts, index):
    """Fraction of the histogrammed voxels above the threshold bin ``index``."""
    counts = np.asarray(counts)
    return float(counts[int(index) + 1:].sum() / counts.sum())


def method_a(histograms, criterion="otsu", mode="per_scan"):
    """Run Method A on one histogram per time step (the first is t = 0).

    Parameters
    ----------
    histograms : array_like
        Shape ``(n_times, n_bins)``.
    criterion : str
        A key of :data:`histdiss.histogram.CRITERIA`.
    mode : {"per_scan", "fixed_t0"}

    Returns
    -------
    dict
        ``threshold_bin`` (per time step), ``f_high`` and ``loss`` (fractions,
        ``loss[0] == 0``).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    find = CRITERIA[criterion]
    histograms = np.asarray(histograms)
    if mode == "per_scan":
        index = np.array([find(h) for h in histograms])
    else:
        index = np.full(len(histograms), find(histograms[0]))
    f_high = np.array([rock_fraction(h, i) for h, i in zip(histograms, index)])
    loss = (f_high[0] - f_high) / f_high[0]
    return {"threshold_bin": index, "f_high": f_high, "loss": loss}

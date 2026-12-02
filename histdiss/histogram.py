"""Grey-level histograms of a volume and the pore/rock threshold criteria.

Thresholds are returned as a bin index: the **last bin of the low-intensity
(pore) class**. A voxel is rock when its value is at or above the upper edge
of that bin, ``threshold_value(edges, index)``.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from histdiss.io import read_block, slice_blocks

# The article's binning: 4096 bins of width 1 m^-1 from -2048 to 2048 m^-1.
DEFAULT_RANGE = (-2048.0, 2048.0)
DEFAULT_BINS = 4096


def bin_edges(value_range=DEFAULT_RANGE, n_bins=DEFAULT_BINS):
    """Return the ``n_bins + 1`` edges of equal-width bins over ``value_range``."""
    return np.linspace(float(value_range[0]), float(value_range[1]), int(n_bins) + 1)


def roi_disk(ny, nx, radius=None):
    """Return the in-plane region of interest: a disk centred on the slice.

    The centre is the middle of the slice, ``((ny - 1) / 2, (nx - 1) / 2)``,
    which is the rotation axis of a standard reconstruction. With ``radius``
    None the whole slice is used and None is returned.
    """
    if radius is None:
        return None
    y, x = np.ogrid[:ny, :nx]
    return (y - (ny - 1) / 2.0) ** 2 + (x - (nx - 1) / 2.0) ** 2 <= float(radius) ** 2


def roi_values(block, disk):
    """Return the finite voxel values of a block of slices inside the ROI, as 1D."""
    block = np.asarray(block)
    values = block[:, disk] if disk is not None else block.reshape(-1)
    return values[np.isfinite(values)]


def bin_index(values, edges):
    """Return the bin of each value, or -1 for values outside the range.

    A value equal to the upper end of the range goes into the last bin.
    """
    lo, hi, n = edges[0], edges[-1], len(edges) - 1
    values = np.asarray(values, dtype=np.float64)
    index = np.floor((values - lo) * (n / (hi - lo))).astype(np.int64)
    index[values == hi] = n - 1
    index[(values < lo) | (values > hi)] = -1
    return index


def volume_histogram(volume, edges, roi_radius=None, z_range=None, block_slices=8):
    """Histogram the finite voxels of a volume inside the ROI, block by block.

    Parameters
    ----------
    volume : array-like
        Shape ``(nz, ny, nx)``, sliceable along z (see :mod:`histdiss.io`).
    edges : numpy.ndarray
        Bin edges, from :func:`bin_edges`.
    roi_radius : float, optional
        Radius, in pixels, of the cylindrical ROI; None for the whole slice.
    z_range : tuple of int, optional
        Half-open range of slices ``(z_start, z_stop)``; default all slices.
    block_slices : int, optional
        Slices read at a time; memory grows with it (about 20 bytes per voxel
        of the block).

    Returns
    -------
    counts : numpy.ndarray
        Voxel count per bin (int64).
    n_out_of_range : int
        Finite voxels in the ROI that fall outside the binning range.
    """
    nz, ny, nx = volume.shape
    z_start, z_stop = z_range if z_range is not None else (0, nz)
    disk = roi_disk(ny, nx, roi_radius)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    n_out_of_range = 0
    for z0, z1 in slice_blocks(z_start, z_stop, block_slices):
        index = bin_index(roi_values(read_block(volume, z0, z1), disk), edges)
        inside = index >= 0
        counts += np.bincount(index[inside], minlength=len(counts))
        n_out_of_range += int((~inside).sum())
    return counts, n_out_of_range


# ---------------------------------------------------------------- thresholds


def otsu(counts):
    """Otsu: the split maximising the between-class variance."""
    counts = np.asarray(counts, dtype=np.float64)
    index = np.arange(len(counts))
    w0 = np.cumsum(counts) / counts.sum()
    mean_cum = np.cumsum(counts * index) / counts.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean_cum[-1] * w0 - mean_cum) ** 2 / (w0 * (1.0 - w0))
    between[~np.isfinite(between)] = -np.inf
    return int(np.argmax(between))


def isodata(counts, max_iter=200):
    """Isodata (Ridler-Calvard): the split equal to the mean of the two class means."""
    counts = np.asarray(counts, dtype=np.float64)
    index = np.arange(len(counts))
    split = int(round(np.average(index, weights=counts)))
    for _ in range(max_iter):
        low, high = counts[:split], counts[split:]
        if low.sum() == 0 or high.sum() == 0:
            break
        mean_low = np.average(index[:split], weights=low)
        mean_high = np.average(index[split:], weights=high)
        new = int(round((mean_low + mean_high) / 2.0))
        if new == split:
            break
        split = new
    return int(np.clip(split, 0, len(counts) - 1))


def minimum_error(counts):
    """Minimum error (Kittler-Illingworth): two Gaussian classes of unequal width."""
    counts = np.asarray(counts, dtype=np.float64)
    index = np.arange(len(counts))
    total = counts.sum()
    w0 = np.cumsum(counts)
    s0 = np.cumsum(counts * index)
    q0 = np.cumsum(counts * index ** 2)
    w1, s1, q1 = total - w0, s0[-1] - s0, q0[-1] - q0
    with np.errstate(divide="ignore", invalid="ignore"):
        var0 = q0 / w0 - (s0 / w0) ** 2
        var1 = q1 / w1 - (s1 / w1) ** 2
        p0, p1 = w0 / total, w1 / total
        criterion = (1.0 + p0 * np.log(var0) + p1 * np.log(var1)
                     - 2.0 * (p0 * np.log(p0) + p1 * np.log(p1)))
    criterion[~np.isfinite(criterion)] = np.inf
    return int(np.argmin(criterion))


def valley(counts, sigma_bins=8.0, prominence=0.01):
    """Valley: the minimum between the two tallest peaks of the smoothed histogram.

    The histogram is smoothed by a Gaussian of ``sigma_bins`` bins first; the
    two tallest peaks with a prominence of at least ``prominence`` times the
    maximum are the pore and rock modes.
    """
    smooth = gaussian_filter1d(np.asarray(counts, dtype=np.float64), float(sigma_bins))
    peaks, _ = find_peaks(smooth, prominence=prominence * smooth.max())
    if len(peaks) < 2:
        raise ValueError(f"the valley needs two peaks, found {len(peaks)}")
    low, high = sorted(peaks[np.argsort(smooth[peaks])[-2:]])
    return int(low + np.argmin(smooth[low:high + 1]))


CRITERIA = {
    "otsu": otsu,
    "isodata": isodata,
    "minimum_error": minimum_error,
    "valley": valley,
}


def threshold_value(edges, index):
    """Grey value at which rock starts: the upper edge of the threshold bin."""
    return float(edges[int(index) + 1])


def class_means(counts, edges, index):
    """Mean grey value of the pore class (bins up to ``index``) and the rock class."""
    counts = np.asarray(counts, dtype=np.float64)
    centres = (edges[:-1] + edges[1:]) / 2.0
    split = int(index) + 1
    pore = np.average(centres[:split], weights=counts[:split])
    rock = np.average(centres[split:], weights=counts[split:])
    return float(pore), float(rock)

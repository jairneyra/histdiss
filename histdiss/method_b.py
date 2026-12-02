"""Method B: rock loss read from the voxel-wise difference of registered volumes.

The volumes must already be registered onto the first one (t = 0): the same
voxel index must point to the same piece of rock at every time step. With
``I0`` the t = 0 volume and ``It`` a later one,

- a voxel is **rock at t = 0** when ``I0 >= T0`` (T0: the t = 0 threshold);
- it **dissolved** by time t when ``I0 - It > tau``;
- ``L_B(t) = N(rock at t = 0 and dissolved) / N(rock at t = 0)``.

``tau = phi * (mean rock grey value - mean pore grey value)``, both means
taken on the t = 0 histogram on either side of T0.
"""

import numpy as np

from histdiss.histogram import class_means, roi_disk
from histdiss.io import TiffStackWriter, read_block, slice_blocks


def tau_from_histogram(counts_t0, edges, threshold_bin, phi=0.4):
    """Return tau, a fraction ``phi`` of the rock-pore contrast at t = 0 (grey units)."""
    pore, rock = class_means(counts_t0, edges, threshold_bin)
    return float(phi) * (rock - pore)


def method_b(volumes, rock_threshold, tau, roi_radius=None, z_range=None,
             block_slices=8, map_paths=None):
    """Count, for each time step, the t = 0 rock voxels that darkened by more than tau.

    Parameters
    ----------
    volumes : sequence of array-like
        Registered volumes in time order; ``volumes[0]`` is the reference.
    rock_threshold : float
        T0: grey value at and above which a t = 0 voxel is rock.
    tau : float
        Darkening, in grey units, that a voxel must exceed to count.
    roi_radius : float, optional
        Radius of the cylindrical ROI in pixels; None for the whole slice.
    z_range : tuple of int, optional
        Half-open range of slices; default all.
    block_slices : int, optional
        Slices read at a time from each volume.
    map_paths : sequence of path, optional
        One TIFF path per volume (None to skip one): writes a uint8 map,
        1 where the voxel was rock at t = 0 and dissolved, 0 elsewhere.

    Returns
    -------
    dict
        ``n_rock_t0`` and ``n_dissolved`` per time step (int64), and
        ``loss`` = ``n_dissolved / n_rock_t0``. Voxels that are NaN in either
        volume of a pair are not counted.
    """
    reference = volumes[0]
    nz, ny, nx = reference.shape
    for v in volumes[1:]:
        if tuple(v.shape) != (nz, ny, nx):
            raise ValueError(f"volume of shape {v.shape} differs from t = 0 {reference.shape}")
    z_start, z_stop = z_range if z_range is not None else (0, nz)
    disk = roi_disk(ny, nx, roi_radius)
    roi = np.ones((ny, nx), bool) if disk is None else disk

    n_rock = np.zeros(len(volumes), dtype=np.int64)
    n_dissolved = np.zeros(len(volumes), dtype=np.int64)
    writers = [TiffStackWriter(p) if p is not None else None for p in (map_paths or [])]
    try:
        for z0, z1 in slice_blocks(z_start, z_stop, block_slices):
            i0 = read_block(reference, z0, z1).astype(np.float32, copy=False)
            rock_t0 = (i0 >= rock_threshold) & roi          # NaN compares as False
            for k, volume in enumerate(volumes):
                it = i0 if k == 0 else read_block(volume, z0, z1).astype(np.float32, copy=False)
                rock = rock_t0 & np.isfinite(it)
                dissolved = rock & (i0 - it > tau)
                n_rock[k] += int(rock.sum())
                n_dissolved[k] += int(dissolved.sum())
                if k < len(writers) and writers[k] is not None:
                    writers[k].write(dissolved.astype(np.uint8))
    finally:
        for w in writers:
            if w is not None:
                w.close()
    return {"n_rock_t0": n_rock, "n_dissolved": n_dissolved, "loss": n_dissolved / n_rock}

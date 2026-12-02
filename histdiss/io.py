"""Open 3D volumes without loading them, and write 3D TIFF stacks.

Every reader returns an object of shape ``(nz, ny, nx)`` that can be sliced
along z (``volume[z0:z1]``) and is read from disk only when sliced, so a
2048^3 float32 volume (32 GiB) never has to fit in memory.
"""

from pathlib import Path

import numpy as np

HDF5_SUFFIXES = (".h5", ".hdf5", ".hdf", ".nxs")
TIFF_SUFFIXES = (".tif", ".tiff")


def open_volume(path, dataset="data", raw_shape=None, raw_dtype="float32", raw_offset=0):
    """Open a volume stored as HDF5, multi-page TIFF or headerless raw binary.

    Parameters
    ----------
    path : str or pathlib.Path
        The file. The format is taken from the extension (``.h5``, ``.hdf5``,
        ``.hdf``, ``.nxs`` for HDF5; ``.tif``, ``.tiff`` for TIFF), unless
        ``raw_shape`` is given, in which case the file is read as raw binary.
    dataset : str, optional
        HDF5 only: path of the 3D dataset inside the file.
    raw_shape : sequence of 3 int, optional
        Raw only: ``(nz, ny, nx)``, x varying fastest (C order).
    raw_dtype : str, optional
        Raw only: element type, e.g. ``"float32"``, ``"uint16"``; prefix
        ``">"`` for big-endian data.
    raw_offset : int, optional
        Raw only: bytes to skip at the start of the file (a header).

    Returns
    -------
    array-like
        Sliceable along the first axis, with ``shape`` and ``dtype``.
    """
    path = Path(path)
    if raw_shape is not None:
        return open_raw(path, raw_shape, raw_dtype, raw_offset)
    suffix = path.suffix.lower()
    if suffix in HDF5_SUFFIXES:
        import h5py

        volume = h5py.File(path, "r")[dataset]
    elif suffix in TIFF_SUFFIXES:
        volume = open_tiff(path)
    else:
        raise ValueError(
            f"{path.name}: unknown format; use an HDF5 or TIFF file, or give the "
            f"raw shape (raw_shape / --raw-shape) to read it as raw binary"
        )
    if len(volume.shape) != 3:
        raise ValueError(f"{path.name}: expected a 3D volume, got shape {volume.shape}")
    return volume


def open_raw(path, shape, dtype="float32", offset=0):
    """Memory-map a headerless binary volume of a known shape.

    A few trailing bytes (such as the final newline some programs append)
    are tolerated; a file shorter than the shape, or longer by a whole slice
    or more, means the shape is wrong and raises an error.
    """
    path = Path(path)
    shape = tuple(int(n) for n in shape)
    dtype = np.dtype(dtype)
    needed = int(np.prod(shape)) * dtype.itemsize
    spare = path.stat().st_size - int(offset) - needed
    slice_bytes = shape[1] * shape[2] * dtype.itemsize
    if spare < 0 or spare >= slice_bytes:
        raise ValueError(
            f"{path.name}: {path.stat().st_size:,} bytes do not match shape {shape} of "
            f"{dtype} after a {offset}-byte header ({needed:,} bytes of data)"
        )
    return np.memmap(path, dtype=dtype, mode="r", offset=int(offset), shape=shape)


class TiffPages:
    """A TIFF that cannot be memory-mapped (e.g. compressed), read one page per slice.

    When the slices are not stored one per page, the file is read whole.
    """

    def __init__(self, path):
        import tifffile

        self._tif = tifffile.TiffFile(path)
        series = self._tif.series[0]
        self.shape = tuple(s for s in series.shape if s != 1)[-3:]
        self.dtype = series.dtype
        self._whole = None
        if len(self.shape) != 3 or len(series.pages) != self.shape[0]:
            self._whole = series.asarray().reshape(series.shape)
            self._whole = self._whole.reshape((-1,) + self._whole.shape[-2:])
            self.shape = self._whole.shape

    def __getitem__(self, key):
        if self._whole is not None:
            return self._whole[key]
        if isinstance(key, (int, np.integer)):
            return self._tif.pages[int(key)].asarray()
        if not isinstance(key, slice):
            raise TypeError("TiffPages supports volume[z] and volume[z0:z1] only")
        pages = range(*key.indices(self.shape[0]))
        return np.stack([self._tif.pages[i].asarray() for i in pages])


def open_tiff(path):
    """Open a multi-page TIFF as a ``(nz, ny, nx)`` volume, memory-mapped if possible."""
    import tifffile

    try:
        volume = tifffile.memmap(path, mode="r")
    except ValueError:            # compressed or not contiguous on disk
        return TiffPages(path)
    return volume if volume.ndim == 3 else volume.reshape((1,) + volume.shape)


class TiffStackWriter:
    """Write a 3D TIFF one block of slices at a time (for volumes larger than memory)."""

    def __init__(self, path):
        import tifffile

        self._writer = tifffile.TiffWriter(path, bigtiff=True)

    def write(self, block):
        """Append the slices of ``block`` (shape ``(n, ny, nx)``)."""
        self._writer.write(np.ascontiguousarray(block), contiguous=True,
                           photometric="minisblack")

    def close(self):
        self._writer.close()


def read_block(volume, z0, z1):
    """Read slices ``z0`` to ``z1 - 1`` of a volume into memory as an ndarray.

    A memory map is copied in one sequential read. Indexing a memory map
    directly (e.g. with the ROI disk) makes the system fetch the file page by
    page, which on network storage was more than ten times slower.
    """
    block = volume[z0:z1]
    return np.array(block) if isinstance(block, np.memmap) else np.asarray(block)


def slice_blocks(z_start, z_stop, block_slices):
    """Yield ``(z0, z1)`` ranges covering ``[z_start, z_stop)`` in blocks."""
    for z0 in range(z_start, z_stop, block_slices):
        yield z0, min(z0 + block_slices, z_stop)

"""histdiss: dissolution rates from 4D micro-CT without segmentation.

Method A reads the rock loss from the grey-level histogram of each volume;
Method B from the voxel-wise difference of volumes registered onto t = 0.
"""

from histdiss.histogram import (
    CRITERIA,
    bin_edges,
    class_means,
    threshold_value,
    volume_histogram,
)
from histdiss.io import open_volume
from histdiss.method_a import method_a
from histdiss.method_b import method_b, tau_from_histogram
from histdiss.rate import fit_rate

__version__ = "1.0.0"

__all__ = [
    "CRITERIA",
    "bin_edges",
    "class_means",
    "fit_rate",
    "method_a",
    "method_b",
    "open_volume",
    "tau_from_histogram",
    "threshold_value",
    "volume_histogram",
]

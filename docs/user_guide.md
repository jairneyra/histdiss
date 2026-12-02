# histdiss user guide

This guide describes the inputs, every option, every output and the expected
behaviour of `scripts/run_methods.py`, and the Python functions behind it.

## 1. Inputs

One volume per time step, given **in time order**. The first volume is the
reference (t = 0) of both methods.

| format | recognised by | options |
|---|---|---|
| HDF5 | `.h5`, `.hdf5`, `.hdf`, `.nxs` | `--dataset` (default `data`): path of the 3D dataset |
| TIFF | `.tif`, `.tiff` | one page per slice; compressed files are read page by page |
| raw binary | `--raw-shape NZ NY NX` given | `--raw-dtype` (default `float32`; `>f4` for big-endian), `--raw-offset` (header bytes, default 0) |

All volumes have the shape `(nz, ny, nx)`: slices along z, x varying fastest.
A raw file may have a few trailing bytes (such as a final newline); a size that
does not match the shape is an error.

Requirements on the data:

- **Method B needs registered volumes**: every time step resampled onto the
  t = 0 grid, so that a voxel index is the same piece of rock at every time.
  Registration is not part of histdiss.
- Grey values are used as they are (for the article: linear attenuation
  coefficient in m⁻¹). The scans must share one grey scale; a global drift of
  the grey values between scans biases both methods.
- Voxels set to **NaN** are treated as having no data and are skipped (in a
  pair, Method B skips a voxel that is NaN in either volume).

## 2. Options

| option | default | meaning |
|---|---|---|
| `volumes` | (required) | the volume files, in time order |
| `--times T0 T1 ...` | (required) | time of each volume in minutes; one value per volume |
| `--out DIR` | (required) | output folder (created if missing) |
| `--roi-radius R` | whole slice | cylindrical region of interest: radius R pixels around the slice centre `((ny-1)/2, (nx-1)/2)` |
| `--z-range START STOP` | all slices | analyse slices START to STOP-1 |
| `--hist-range LO HI` | -2048 2048 | grey-value range of the histogram |
| `--bins N` | 4096 | number of equal-width bins (default width: 1 grey unit) |
| `--criteria ...` | all four | Method A threshold criteria: `otsu`, `isodata`, `minimum_error`, `valley` |
| `--b-criterion C` | `otsu` | criterion for the t = 0 rock threshold of Method B |
| `--phi PHI` | 0.4 | τ as a fraction of the rock-pore contrast at t = 0 |
| `--fit-window START END` | 10 60 | time window (minutes, inclusive) of the rate fit |
| `--block-slices N` | 8 | slices read at a time from each volume |
| `--dissolution-maps` | off | write the Method B maps (`dissolution_map_tXX.tif`) |
| `--dataset`, `--raw-shape`, `--raw-dtype`, `--raw-offset` | | input format, see section 1 |

## 3. What is computed

**Histogram.** For each volume, the finite voxels inside the ROI are counted
in `--bins` equal bins over `--hist-range`. Voxels outside the range are not
histogrammed; their number is reported in `run_parameters.json`
(`out_of_range_voxels`).

**Threshold.** Each criterion returns a bin: the last bin of the pore class.
Rock starts at the upper edge of that bin, the `threshold_value`, and a voxel
is rock when its value is at or above it.

| criterion | rule |
|---|---|
| `otsu` | maximises the between-class variance |
| `isodata` | iterative intermeans (Ridler-Calvard): the threshold equals the mean of the two class means |
| `minimum_error` | Kittler-Illingworth: minimum classification error for two Gaussian classes of unequal width |
| `valley` | histogram smoothed by a Gaussian of 8 bins; minimum between its two tallest peaks (prominence ≥ 1 % of the maximum) |

Mode `per_scan` recomputes the threshold on every time step; mode `fixed_t0`
uses the t = 0 threshold for all of them. When a criterion cannot be applied
(e.g. the valley when a histogram has fewer than two peaks), that
criterion/mode is skipped with a message.

**Method A.** `f_high(t)` = voxels above the threshold / voxels histogrammed;
`L(t) = (f_high(0) - f_high(t)) / f_high(0)`.

**Method B.** With `T0` the t = 0 threshold (`--b-criterion`) and
`Ī_pore`, `Ī_rock` the mean grey value of each class in the t = 0 histogram,
`τ = φ (Ī_rock - Ī_pore)`. A voxel is counted at time t when
`I0 ≥ T0` and `I0 - It > τ`; `L_B(t) = N(counted) / N(I0 ≥ T0)`, both
inside the ROI. τ separates real dissolution (a rock voxel that became pore
darkens by about the full rock-pore contrast) from noise and partial-volume
changes.

**Rate.** Least-squares line `L = a + b t` (free intercept) over the time
steps inside `--fit-window`; the 95 % confidence interval of `b` uses
Student's t with n - 2 degrees of freedom. Rates are in % per minute.

## 4. Outputs

All in `--out`. Times are in minutes, losses in %.

| file | columns |
|---|---|
| `histograms.csv` | `bin_centre` (grey units), then one count column per time step (`t00`, `t10`, ...) |
| `thresholds.csv` | `time_min`, `criterion`, `mode`, `threshold_bin`, `threshold_value` |
| `rock_loss_methodA.csv` | `time_min`, `criterion`, `mode`, `threshold_value`, `f_high`, `loss_pct` |
| `rock_loss_methodB.csv` | `time_min`, `n_rock_t0`, `n_dissolved`, `loss_pct`, `rock_threshold`, `tau`, `phi` |
| `rates.csv` | `method`, `criterion`, `mode`, `window_start_min`, `window_end_min`, `rate_pct_per_min`, `ci95_low`, `ci95_high`, `r2`, `n_points` |
| `rock_loss.png` | loss against time: Method A (each criterion, per scan) and Method B |
| `run_parameters.json` | the options of the run and the out-of-range voxel counts |
| `dissolution_map_tXX.tif` | (`--dissolution-maps`) uint8 volume per later time step: 1 where Method B counted the voxel |

The maps have the size of the analysed volume (1 byte per voxel, about 6.7 GB
each for 2048 × 2048 × 1601).

## 5. Expected behaviour and requirements

- **Memory**: about 20 bytes per voxel of a block of `--block-slices` slices
  per volume being read; with 2048 × 2048 slices and the default 8 slices,
  about 1 GB. Increase `--block-slices` on machines with more memory to read
  in larger pieces.
- **Time**: each volume is read twice (once for its histogram, once for
  Method B). The code is single-threaded NumPy. The example takes seconds on a
  laptop. For the seven 2048 × 2048 × 1601 float32 volumes of the article, read
  from network storage with a cylindrical ROI of radius 1006 px, a run took
  about 19 minutes on one core of an AMD EPYC 9334 (about 2 minutes per volume
  for the histograms, 5 minutes for Method B).
- **ROI**: a cylinder centred on the slice. Choose the radius from your own
  scan, e.g. the reconstruction circle minus any rim you do not trust (in the
  article: 1006 px, which leaves out the outer 13 px of the 1019 px
  reconstruction circle, where the non-local means filter had smeared the
  background into the sample). For other shapes, set the excluded voxels to
  NaN or crop the volumes beforehand.
- The example data is a small local crop around a wormhole: its rates are
  much higher than those of the whole sample.

## 6. Python API

```python
from histdiss import (open_volume, bin_edges, volume_histogram, CRITERIA,
                      threshold_value, method_a, method_b, tau_from_histogram, fit_rate)

volumes = [open_volume(p) for p in paths]                     # lazy, sliceable along z
edges = bin_edges((-2048, 2048), 4096)
hists = [volume_histogram(v, edges, roi_radius=1006)[0] for v in volumes]

a = method_a(hists, criterion="otsu", mode="per_scan")        # threshold_bin, f_high, loss
i0 = CRITERIA["otsu"](hists[0])
b = method_b(volumes, threshold_value(edges, i0),
             tau_from_histogram(hists[0], edges, i0, phi=0.4), roi_radius=1006)
fit = fit_rate(times_min, 100 * a["loss"], window=(10, 60))  # rate, ci95_low, ci95_high, r2
```

`scripts/run_methods.py` also exposes `run(volumes, times_min, out_dir, ...)`,
which takes already-opened volumes (any array-like of shape `(nz, ny, nx)`
sliceable along z) and writes every output.

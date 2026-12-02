# histdiss

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24751195.svg)](https://doi.org/10.5281/zenodo.24751195)

**Dissolution rates from 4D X-ray micro-CT without segmentation.**

`histdiss` estimates how fast rock dissolves during reactive flow from a time
series of micro-CT volumes of the same sample, using two methods that need no
segmentation and no manual masking:

- **Method A, direct histogram.** For each volume, the grey-level histogram is
  split into pore and rock by a threshold (Otsu, isodata, minimum error or
  valley; recomputed on every scan or fixed at t = 0). The rock fraction is
  `f_high(t)` and the rock loss is `L(t) = (f_high(0) - f_high(t)) / f_high(0)`.
- **Method B, voxel-wise difference.** On volumes **registered onto t = 0**,
  `ΔI = I0 - It`. The rock loss `L_B(t)` is the number of voxels that were rock
  at t = 0 (above the t = 0 Otsu threshold) and darkened by more than
  `τ = φ (Ī_rock - Ī_pore)` (φ = 0.4), divided by the number of rock voxels at t = 0.

The **rate** is the slope of a straight line (free intercept) fitted to L(t)
between 10 and 60 min, with its 95 % confidence interval.

This is the code of the article *Histogram-based quantification of dissolution
rates from time-resolved X-ray microtomography of reactive flow* (submitted to
*Computers & Geosciences*).

## Registration is a prerequisite of Method B

Method B compares each voxel with the same voxel at t = 0, so the volumes it
receives must already be registered onto the first one. `histdiss` does **not**
register volumes. In the article, the volumes were registered rigidly before
the analysis (and filtered with a non-local means filter); any registration
tool that resamples every time step onto the t = 0 grid can be used. Method A
does not need voxel correspondence, but in the article it was applied to the
same registered volumes.

## Installation

Python 3.10 or later. With pip:

```bash
git clone https://github.com/jairneyra/histdiss.git
cd histdiss
pip install -r requirements.txt
```

or with conda: `conda env create -f environment.yml && conda activate histdiss`.

Dependencies: numpy, scipy, pandas, matplotlib, tifffile, h5py. The tutorial
also needs Jupyter (`pip install jupyterlab`).

## Quick start

The repository ships a small example (`data/example/`, 115 MB): the same
10-slice, 640 × 640 crop of seven registered volumes, t = 0 to 60 min.

```bash
python scripts/run_methods.py data/example/t00.tif data/example/t10.tif \
    data/example/t20.tif data/example/t30.tif data/example/t40.tif \
    data/example/t50.tif data/example/t60.tif \
    --times 0 10 20 30 40 50 60 --out results/example
```

This writes, in `results/example/`:

| file | content |
|---|---|
| `histograms.csv` | bin centre (m⁻¹) and the count of every time step |
| `thresholds.csv` | threshold of every time step, criterion and mode |
| `rock_loss_methodA.csv` | f_high and loss (%) per time step, criterion and mode |
| `rock_loss_methodB.csv` | rock voxels at t = 0, dissolved voxels and loss (%) per time step |
| `rates.csv` | rate (%/min), 95 % CI and r² of each method and criterion |
| `rock_loss.png` | rock-loss curves of both methods |
| `dissolution_map_tXX.tif` | with `--dissolution-maps`: voxels counted by Method B |

The step-by-step tutorial is [`examples/tutorial.ipynb`](examples/tutorial.ipynb).
The full description of inputs, options and outputs is in
[`docs/user_guide.md`](docs/user_guide.md).

## Your own data

- One volume per time step, in time order, the first being the reference
  (t = 0): HDF5 (`--dataset` names the 3D dataset), multi-page TIFF, or raw
  binary (`--raw-shape NZ NY NX --raw-dtype float32 --raw-offset 0`).
- Volumes are read a few slices at a time (`--block-slices`), so 2048³ float32
  volumes (32 GiB each) are processed with about 1 GB of memory.
- `--roi-radius R` restricts the analysis to a cylinder of radius R pixels
  centred on the slice (for instance the useful part of the reconstruction
  circle); without it the whole slice is used. Voxels holding NaN are treated
  as having no data and are skipped.
- The histogram range must cover your grey values (`--hist-range`, `--bins`).

## Reproducing the article

The full dataset (seven registered 2048³ float32 volumes, about 27 GB each) is not
distributed with this repository because of its size. It is available from the
corresponding author (jair.neyra@lnls.br) on reasonable request.

With the full volumes, `scripts/run_methods.py` with `--roi-radius 1006` (otherwise the
default options) reproduces the values reported in the article.

The example subvolume in `data/example/` runs the complete workflow in minutes; its
expected outputs are checked by `tests/test_example.py`. Its absolute values differ from
those of the article because it covers only part of the sample.

## Tests

```bash
python -m pytest tests          # or: python tests/test_example.py
```

The tests check the methods on synthetic volumes, the three file formats, and
a run on the example data against the values saved in
`tests/expected_example.json`.

## Citation

If you use this code, please cite the article (citation metadata in
[`CITATION.cff`](CITATION.cff)):

> Neyra, J. R., Lucas-Oliveira, E., Salvador, A. J., Archilha, N. L., Aum, P. T. P.
> Histogram-based quantification of dissolution rates from time-resolved X-ray
> microtomography of reactive flow. Submitted to *Computers & Geosciences*.

Software: Neyra, J. R. (2026). histdiss v1.0.0. Zenodo. https://doi.org/10.5281/zenodo.24751195

## License

MIT, see [`LICENSE`](LICENSE).

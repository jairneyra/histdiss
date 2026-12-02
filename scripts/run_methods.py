"""Run Methods A and B on a time series of volumes and write the results.

Example (the data shipped with the repository)::

    python scripts/run_methods.py data/example/t*.tif \\
        --times 0 10 20 30 40 50 60 --out results/example

See docs/user_guide.md for every option and output.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from histdiss import (  # noqa: E402
    CRITERIA,
    bin_edges,
    fit_rate,
    method_a,
    method_b,
    open_volume,
    tau_from_histogram,
    threshold_value,
    volume_histogram,
)
from histdiss.method_a import MODES  # noqa: E402


def run(volumes, times_min, out_dir, roi_radius=None, z_range=None,
        value_range=(-2048.0, 2048.0), n_bins=4096, criteria=tuple(CRITERIA),
        b_criterion="otsu", phi=0.4, fit_window=(10.0, 60.0), block_slices=8,
        dissolution_maps=False, log=print):
    """Run both methods on opened volumes and write every output to ``out_dir``.

    ``volumes`` are array-likes in time order (see :func:`histdiss.open_volume`);
    ``volumes[0]`` is the t = 0 reference. Returns the output tables as a dict
    of pandas DataFrames.
    """
    if len(volumes) != len(times_min):
        raise ValueError(f"{len(volumes)} volumes but {len(times_min)} times")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    times = np.asarray(times_min, dtype=float)
    labels = [f"t{int(t):02d}" if float(t).is_integer() else f"t{t:g}" for t in times]
    edges = bin_edges(value_range, n_bins)
    centres = (edges[:-1] + edges[1:]) / 2.0

    # 1. One histogram per volume (Method A, and the t = 0 statistics of Method B).
    hists, out_of_range = [], []
    for label, volume in zip(labels, volumes):
        start = time.perf_counter()
        counts, n_out = volume_histogram(volume, edges, roi_radius, z_range, block_slices)
        hists.append(counts)
        out_of_range.append(n_out)
        log(f"histogram {label}: {counts.sum():,} voxels ({time.perf_counter() - start:.1f} s)")
    hists = np.array(hists)

    # 2. Thresholds and Method A, for every criterion, per scan and fixed at t = 0.
    threshold_rows, a_rows, rate_rows = [], [], []
    for criterion in criteria:
        for mode in MODES:
            try:
                result = method_a(hists, criterion, mode)
            except ValueError as error:          # e.g. no valley in a histogram
                log(f"method A, {criterion} {mode}: skipped ({error})")
                continue
            for k, label in enumerate(labels):
                value = threshold_value(edges, result["threshold_bin"][k])
                threshold_rows.append({"time_min": times[k], "criterion": criterion,
                                       "mode": mode, "threshold_bin": int(result["threshold_bin"][k]),
                                       "threshold_value": value})
                a_rows.append({"time_min": times[k], "criterion": criterion, "mode": mode,
                               "threshold_value": value, "f_high": result["f_high"][k],
                               "loss_pct": 100.0 * result["loss"][k]})
            rate_rows.append({"method": "A", "criterion": criterion, "mode": mode,
                              **_rate_columns(times, 100.0 * result["loss"], fit_window)})

    # 3. Method B: t = 0 threshold and tau from the t = 0 histogram, then one pass.
    index0 = CRITERIA[b_criterion](hists[0])
    rock_threshold = threshold_value(edges, index0)
    tau = tau_from_histogram(hists[0], edges, index0, phi)
    log(f"method B: rock at t=0 above {rock_threshold:g}, tau = {tau:.2f} (phi = {phi})")
    map_paths = ([None] + [out / f"dissolution_map_{label}.tif" for label in labels[1:]]
                 if dissolution_maps else None)
    start = time.perf_counter()
    b = method_b(volumes, rock_threshold, tau, roi_radius, z_range, block_slices, map_paths)
    log(f"method B: {time.perf_counter() - start:.1f} s")
    b_table = pd.DataFrame({"time_min": times, "n_rock_t0": b["n_rock_t0"],
                            "n_dissolved": b["n_dissolved"], "loss_pct": 100.0 * b["loss"],
                            "rock_threshold": rock_threshold, "tau": tau, "phi": phi})
    rate_rows.append({"method": "B", "criterion": b_criterion, "mode": "fixed_t0",
                      **_rate_columns(times, 100.0 * b["loss"], fit_window)})

    # 4. Write the tables, the figure and the parameters of the run.
    tables = {
        "histograms": pd.DataFrame({"bin_centre": centres,
                                    **{label: h for label, h in zip(labels, hists)}}),
        "thresholds": pd.DataFrame(threshold_rows),
        "rock_loss_methodA": pd.DataFrame(a_rows),
        "rock_loss_methodB": b_table,
        "rates": pd.DataFrame(rate_rows),
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    plot_rock_loss(tables["rock_loss_methodA"], b_table, out / "rock_loss.png")
    parameters = {"times_min": times.tolist(), "roi_radius": roi_radius,
                  "z_range": list(z_range) if z_range else None,
                  "value_range": list(value_range), "n_bins": n_bins,
                  "criteria": list(criteria), "b_criterion": b_criterion, "phi": phi,
                  "fit_window_min": list(fit_window), "out_of_range_voxels": out_of_range}
    (out / "run_parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")
    log(f"results written to {out}")
    return tables


def _rate_columns(times, loss_pct, window):
    fit = fit_rate(times, loss_pct, window)
    return {"window_start_min": window[0], "window_end_min": window[1],
            "rate_pct_per_min": fit["rate"], "ci95_low": fit["ci95_low"],
            "ci95_high": fit["ci95_high"], "r2": fit["r2"], "n_points": fit["n_points"]}


def plot_rock_loss(a_table, b_table, path):
    """Rock loss against time: Method A per criterion (per scan) and Method B."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    per_scan = a_table[a_table["mode"] == "per_scan"]
    for criterion, rows in per_scan.groupby("criterion", sort=False):
        ax.plot(rows["time_min"], rows["loss_pct"], "o-", ms=4, label=f"Method A, {criterion}")
    ax.plot(b_table["time_min"], b_table["loss_pct"], "k^--", ms=5, label="Method B")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("rock loss (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Dissolution rates from a 4D micro-CT series: Methods A and B.")
    parser.add_argument("volumes", nargs="+",
                        help="one volume per time step, in time order (HDF5, TIFF or raw)")
    parser.add_argument("--times", nargs="+", type=float, required=True,
                        help="time of each volume, in minutes (the first is the reference)")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--roi-radius", type=float, default=None,
                        help="radius in pixels of a cylindrical ROI centred on the slice; "
                             "default: the whole slice")
    parser.add_argument("--z-range", nargs=2, type=int, default=None, metavar=("START", "STOP"),
                        help="analyse slices START to STOP-1 only")
    parser.add_argument("--hist-range", nargs=2, type=float, default=[-2048.0, 2048.0],
                        metavar=("LO", "HI"), help="grey-value range of the histogram")
    parser.add_argument("--bins", type=int, default=4096, help="number of histogram bins")
    parser.add_argument("--criteria", nargs="+", default=list(CRITERIA), choices=list(CRITERIA),
                        help="threshold criteria for Method A")
    parser.add_argument("--b-criterion", default="otsu", choices=list(CRITERIA),
                        help="criterion for the t=0 rock threshold of Method B")
    parser.add_argument("--phi", type=float, default=0.4,
                        help="tau as a fraction of the rock-pore contrast at t=0")
    parser.add_argument("--fit-window", nargs=2, type=float, default=[10.0, 60.0],
                        metavar=("START", "END"), help="time window of the rate fit, minutes")
    parser.add_argument("--block-slices", type=int, default=8,
                        help="slices read at a time (memory ~ 20 bytes per voxel of a block)")
    parser.add_argument("--dissolution-maps", action="store_true",
                        help="also write dissolution_map_tXX.tif (uint8) for Method B")
    parser.add_argument("--dataset", default="data", help="HDF5: dataset path in the file")
    parser.add_argument("--raw-shape", nargs=3, type=int, default=None,
                        metavar=("NZ", "NY", "NX"), help="read the volumes as raw binary")
    parser.add_argument("--raw-dtype", default="float32", help="raw: element type")
    parser.add_argument("--raw-offset", type=int, default=0, help="raw: header bytes to skip")
    args = parser.parse_args(argv)

    volumes = [open_volume(p, args.dataset, args.raw_shape, args.raw_dtype, args.raw_offset)
               for p in args.volumes]
    run(volumes, args.times, args.out, roi_radius=args.roi_radius, z_range=args.z_range,
        value_range=tuple(args.hist_range), n_bins=args.bins, criteria=args.criteria,
        b_criterion=args.b_criterion, phi=args.phi, fit_window=tuple(args.fit_window),
        block_slices=args.block_slices, dissolution_maps=args.dissolution_maps)


if __name__ == "__main__":
    main()

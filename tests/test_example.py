"""Tests of histdiss: small synthetic checks, and a run on the example data
compared with the values saved in tests/expected_example.json.

Run with ``python -m pytest tests`` or, without pytest, ``python tests/test_example.py``.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from histdiss import (  # noqa: E402
    CRITERIA,
    bin_edges,
    fit_rate,
    method_a,
    method_b,
    open_volume,
    threshold_value,
    volume_histogram,
)
import run_methods  # noqa: E402

EXAMPLE = ROOT / "data" / "example"
EXPECTED = Path(__file__).with_name("expected_example.json")


def _two_phase_volume(seed=0):
    """A 4 x 64 x 64 volume: pore (mean -300) and rock (mean 300) voxels."""
    rng = np.random.default_rng(seed)
    rock = rng.random((4, 64, 64)) < 0.7
    return np.where(rock, rng.normal(300, 40, rock.shape), rng.normal(-300, 40, rock.shape))


def test_thresholds_fall_between_the_two_phases():
    counts, _ = volume_histogram(_two_phase_volume(), bin_edges())
    for name, find in CRITERIA.items():
        value = threshold_value(bin_edges(), find(counts))
        assert -150 < value < 150, f"{name} threshold {value} is not between the phases"


def test_roi_and_nan_are_excluded():
    volume = np.ones((2, 11, 11), dtype=np.float32)
    volume[0, 5, 5] = np.nan
    counts, _ = volume_histogram(volume, bin_edges(), roi_radius=1.0)
    # the disk of radius 1 holds 5 pixels per slice; one of them is NaN
    assert counts.sum() == 9


def test_method_a_on_a_known_loss():
    edges = bin_edges()
    base = _two_phase_volume()
    later = base.copy()
    later[base > 0] -= 600 * (np.arange(base[base > 0].size) % 10 == 0)  # 10 % of rock dissolves
    hists = [volume_histogram(v, edges)[0] for v in (base, later)]
    loss = method_a(hists, "otsu", "per_scan")["loss"]
    assert abs(loss[1] - 0.10) < 0.01


def test_method_b_counts_the_darkened_rock():
    base = _two_phase_volume()
    later = base.copy()
    rock = base >= 0
    dissolved = rock & (np.arange(base.size).reshape(base.shape) % 4 == 0)
    later[dissolved] = -300.0
    result = method_b([base, later], rock_threshold=0.0, tau=200.0)
    assert result["n_dissolved"][0] == 0
    assert result["n_dissolved"][1] == dissolved.sum()
    assert result["n_rock_t0"][1] == rock.sum()


def test_fit_rate_recovers_a_line():
    t = np.array([0, 10, 20, 30, 40, 50, 60.0])
    fit = fit_rate(t, 0.5 + 0.05 * t)
    assert abs(fit["rate"] - 0.05) < 1e-12 and abs(fit["intercept"] - 0.5) < 1e-9
    assert fit["n_points"] == 6 and fit["ci95_low"] <= 0.05 <= fit["ci95_high"]


def test_the_three_file_formats_read_the_same_volume():
    import h5py
    import tifffile

    volume = _two_phase_volume().astype(np.float32)
    # ignore_cleanup_errors: on Windows the memory maps keep the files open
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        tifffile.imwrite(tmp / "v.tif", volume, photometric="minisblack")
        tifffile.imwrite(tmp / "vz.tif", volume, photometric="minisblack", compression="zlib")
        tifffile.imwrite(tmp / "vs.tif", volume, photometric="rgb",          # slices stored as
                         planarconfig="separate", compression="zlib")  # samples of one page
        with h5py.File(tmp / "v.h5", "w") as f:
            f["data"] = volume
        (tmp / "v.raw").write_bytes(b"HEADER" + volume.tobytes())
        readers = [open_volume(tmp / "v.tif"), open_volume(tmp / "vz.tif"),
                   open_volume(tmp / "vs.tif"), open_volume(tmp / "v.h5"),
                   open_volume(tmp / "v.raw", raw_shape=volume.shape, raw_offset=6)]
        for reader in readers:
            assert np.array_equal(np.asarray(reader[1:3]), volume[1:3])


def example_results(out_dir):
    """Run the command-line workflow on the example data and return its tables."""
    files = sorted(EXAMPLE.glob("t*.tif"))
    meta = json.loads((EXAMPLE / "metadata.json").read_text())
    volumes = [open_volume(f) for f in files]
    return run_methods.run(volumes, meta["time_min"], out_dir, dissolution_maps=True,
                           log=lambda message: None)


def summarise(tables):
    """The numbers the expected-value file stores."""
    a = tables["rock_loss_methodA"]
    rates = tables["rates"]
    return {
        "methodA_loss_pct": {f"{c}/{m}": rows["loss_pct"].round(6).tolist()
                             for (c, m), rows in a.groupby(["criterion", "mode"], sort=False)},
        "methodB_loss_pct": tables["rock_loss_methodB"]["loss_pct"].round(6).tolist(),
        "methodB_tau": round(float(tables["rock_loss_methodB"]["tau"].iloc[0]), 6),
        "rates_pct_per_min": {f"{r.method}/{r.criterion}/{r.mode}": round(r.rate_pct_per_min, 8)
                              for r in rates.itertuples()},
    }


def test_example_matches_expected_values():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tables = example_results(tmp)
        written = sorted(p.name for p in Path(tmp).iterdir())
    for name in ("histograms.csv", "thresholds.csv", "rock_loss_methodA.csv",
                 "rock_loss_methodB.csv", "rates.csv", "rock_loss.png",
                 "dissolution_map_t60.tif"):
        assert name in written, f"{name} was not written"
    got, expected = summarise(tables), json.loads(EXPECTED.read_text())
    assert got.keys() == expected.keys()
    for key in got:
        np.testing.assert_allclose(_flat(got[key]), _flat(expected[key]), rtol=0, atol=1e-6,
                                   err_msg=key)


def _flat(value):
    if isinstance(value, dict):
        return [x for k in sorted(value) for x in _flat(value[k])]
    return list(np.ravel(value))


if __name__ == "__main__":
    if "--save-expected" in sys.argv:          # maintainers only: refresh the reference values
        with tempfile.TemporaryDirectory() as tmp:
            EXPECTED.write_text(json.dumps(summarise(example_results(tmp)), indent=1) + "\n")
        print(f"written {EXPECTED}")
        sys.exit(0)
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")

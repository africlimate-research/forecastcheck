"""Rain truth units: a truth stored in mm/hr (IMERG) must read exactly like the same
rain stored in mm/day (CHIRPS, gauges).

Every rain reader assumes mm/day (thresholds are daily totals; the calibration divides
by 24 to reach the forecasts' mm/hr). Without the conversion an mm/hr truth is read 24
times too small: calibrated forecasts trained on it and threshold curves built from it
are wrong with no error. These tests pin the conversion in the helper and in the two
gridded readers, the calibration's and the verification's.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from verification.store import obs_in_daily_units

_DAILY = np.array([[[0.0, 2.4], [12.0, 48.0]],
                   [[1.2, 0.0], [24.0, 60.0]]], dtype="float32")   # mm/day


def _rain(values, units):
    da = xr.DataArray(values, dims=("time", "lat", "lon"), name="precipitation",
                      coords={"time": pd.date_range("2025-01-01", periods=2),
                              "lat": [-6.05, -5.95], "lon": [35.05, 35.15]})
    if units is not None:
        da.attrs["units"] = units
    return da


@pytest.mark.parametrize("units", ["mm/hr", "mm/h", "mm h-1"])
def test_hourly_rate_becomes_daily_total(units):
    out = obs_in_daily_units(_rain(_DAILY / 24.0, units), "precipitation")
    np.testing.assert_allclose(out.values, _DAILY, rtol=1e-6)
    assert out.attrs["units"] == "mm/day"


@pytest.mark.parametrize("units", ["mm/day", "mm d-1", "mm", None])
def test_daily_total_and_unlabelled_are_unchanged(units):
    # No units: the CHIRPS and gauge files written before units were checked.
    out = obs_in_daily_units(_rain(_DAILY, units), "precipitation")
    np.testing.assert_array_equal(out.values, _DAILY)


def test_unknown_rain_unit_raises():
    with pytest.raises(ValueError, match="units"):
        obs_in_daily_units(_rain(_DAILY, "kg m-2 s-1"), "precipitation")


def test_temperature_is_never_converted():
    t = _rain(_DAILY + 20.0, "°C")
    assert obs_in_daily_units(t, "temperature_max") is t


def _write_truth(root, product, values, units):
    """One truth year for Tanzania under ``root``, at the path the store reads."""
    from verification.store import CountryStore
    # The store accepts only a product that has a folder on disk: make it first.
    (root / "tanzania" / "truth" / product / "gridded" / "precipitation").mkdir(
        parents=True, exist_ok=True)
    path = CountryStore.current().truth(target="gridded", variable="precipitation",
                                        year=2025, product=product)
    path.parent.mkdir(parents=True, exist_ok=True)
    _rain(values, units).to_dataset().to_netcdf(path)
    return path


@pytest.mark.parametrize("product,values,units", [
    ("imerg", _DAILY / 24.0, "mm/hr"),
    ("chirps", _DAILY, "mm/day"),
])
def test_readers_agree_whatever_the_stored_unit(tmp_path, monkeypatch,
                                                product, values, units):
    """The calibration reads mm/hr and the verification's threshold samples read mm/day,
    for an IMERG-style and a CHIRPS-style file holding the same rain."""
    monkeypatch.setenv("VERIFICATION_COUNTRY", "Tanzania")
    monkeypatch.setenv("VERIFICATION_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("VERIFICATION_TRUTH_PRODUCT", product)
    _write_truth(tmp_path, product, values, units)

    from calibration import run
    from verification import diagnostics

    calib = run._load_obs(2025, "precipitation")              # the IDR's mm/hr
    np.testing.assert_allclose(calib.values, _DAILY / 24.0, rtol=1e-6)

    metric = diagnostics._load_gridded_obs("precipitation", 2025)   # mm/hr as well
    np.testing.assert_allclose(metric.values, _DAILY / 24.0, rtol=1e-6)

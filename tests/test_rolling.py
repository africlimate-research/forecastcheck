"""The last-12-months view (verification.rolling) and the dashboard readers that serve it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from verification import curves, rolling
from verification.diagnostics import annual_monthly_averages


# ── the span ───────────────────────────────────────────────────────────────────────────
def test_span_mixes_two_years():
    s = rolling.Span(2025, 9)
    assert s.previous_months == (10, 11, 12)
    assert s.current_months == tuple(range(1, 10))
    assert s.label == "Oct 2024 – Sep 2025"
    assert s.year_of(11) == 2024 and s.year_of(3) == 2025
    assert "3 months from the 2024 scores, 9 from 2025" in s.note()


def test_span_of_a_full_year_and_of_a_first_year():
    assert rolling.Span(2025, 12).label == "Jan–Dec 2025"
    assert rolling.Span(2025, 12).previous_months == ()
    assert "2024 has not been scored" in rolling.Span(2025, 2, has_previous=False).note()


def test_year_options_put_the_12_months_first():
    assert rolling.year_options(["2024", rolling.LAST12, "2025"]) == \
        [rolling.LAST12, "2025", "2024"]
    assert rolling.year_label(rolling.LAST12) == "Last 12 months"
    assert rolling.year_label("2025") == "2025"


# ── mean scores: exact against a direct computation ────────────────────────────────────
def _daily_field(seed=0):
    """Two years of a daily (time, lat, lon) score, 2025 ending on 30 Sep."""
    rng = np.random.default_rng(seed)
    time = pd.date_range("2024-01-01", "2025-09-30", freq="D")
    data = rng.gamma(2.0, 1.0, size=(time.size, 3, 4))
    data[:, 0, 0] = np.nan                                  # a cell outside the country
    return xr.DataArray(data, dims=("time", "lat", "lon"),
                        coords={"time": time, "lat": [0.0, 0.1, 0.2],
                                "lon": [1.0, 1.1, 1.2, 1.3]})


MASKS = {"low": np.array([[True, True, False, False]] * 3),
         "high": np.array([[False, False, True, True]] * 3)}


def _summary(da, year):
    return annual_monthly_averages(da.sel(time=str(year)), band_masks=MASKS)


def test_twelve_months_equal_scoring_those_days_directly():
    da = _daily_field()
    prev, cur = _summary(da, 2024), _summary(da, 2025)
    span = rolling.span_for(2025, rolling.scored_months(cur), True)
    assert span == rolling.Span(2025, 9)

    out = rolling.compose_summary(prev, cur, span)
    window = da.sel(time=slice("2024-10-01", "2025-09-30"))
    direct_map = window.mean("time")
    np.testing.assert_allclose(out["annual_spatial_average"].squeeze("year").values,
                               direct_map.values, rtol=1e-12)
    np.testing.assert_allclose(out["annual_average"].values.item(),
                               float(direct_map.mean()), rtol=1e-12)
    for i, label in enumerate(out["altitude"].values):
        want = float(direct_map.where(MASKS[str(label)]).mean())
        got = out["annual_average_by_altitude"].sel(altitude=label).values.item()
        assert got == pytest.approx(want, rel=1e-12)
    # each month comes from the year it belongs to
    assert out["monthly_average"].sel(month=11).item() == \
        pytest.approx(prev["monthly_average"].sel(month=11).item())
    assert out["monthly_average"].sel(month=3).item() == \
        pytest.approx(cur["monthly_average"].sel(month=3).item())
    assert int(out["month_days"].sum()) == window.sizes["time"]
    # same variables and dims as a calendar-year file, so every reader works on it
    for name in cur.data_vars:
        assert set(out[name].dims) == set(cur[name].dims) | (
            {"month"} if "month" in cur[name].dims else set()), name


def test_without_the_previous_year_only_the_current_months_count():
    da = _daily_field(1)
    cur = _summary(da, 2025)
    out = rolling.compose_summary(None, cur, rolling.Span(2025, 9, has_previous=False))
    np.testing.assert_allclose(out["annual_average"].values, cur["annual_average"].values,
                               rtol=1e-12)
    assert np.isnan(out["monthly_average"].sel(month=12).item())


def test_old_files_without_month_days_fall_back_to_the_calendar():
    da = _daily_field(2)
    cur = _summary(da, 2025).drop_vars("month_days")
    assert rolling.scored_months(cur) == list(range(1, 10))
    out = rolling.compose_summary(None, cur, rolling.Span(2025, 9, has_previous=False))
    assert out["month_days"].sel(month=2).item() == 28


# ── threshold-curve stores ─────────────────────────────────────────────────────────────
def _roc_store(seed):
    rng = np.random.default_rng(seed)
    shape = (3, 12, 2, 1, 5)
    dims = ("region", "month", "threshold", "altitude", "prob")
    ds = xr.Dataset({k: (dims, rng.integers(0, 50, size=shape))
                     for k in rolling.ROC_COUNT_FIELDS},
                    coords={"region": [1, 2, 3], "month": list(range(1, 13)),
                            "threshold": [1, 10], "altitude": ["all"],
                            "prob": np.linspace(0.1, 1, 5)})
    return ds


def test_roc_of_the_12_months_is_the_sum_of_its_months():
    prev, cur = _roc_store(0), _roc_store(1)
    span = rolling.Span(2025, 9)
    out = curves.roc_for(rolling.compose_roc_store(prev, cur, span))
    a = curves.roc_for(prev, months=[10, 11, 12])
    b = curves.roc_for(cur, months=list(range(1, 10)))
    for k in rolling.ROC_COUNT_FIELDS:
        np.testing.assert_array_equal(out[k].values, a[k].values + b[k].values)
    # a season inside the window reads the right year for each of its months
    ond = curves.roc_for(rolling.compose_roc_store(prev, cur, span), months=[10, 11, 12])
    np.testing.assert_array_equal(ond["hits"].values, a["hits"].values)


def _rel_store(seed, days, lower):
    rng = np.random.default_rng(seed)
    n_bin = 3
    shape = (2, days.size, n_bin, 1, 1)
    dims = ("region", "day", "bin", "threshold", "altitude")
    total = rng.integers(1, 20, size=shape)
    events = (total * rng.random(shape)).astype(int)
    edges = np.array(lower + [1.0])
    return xr.Dataset(
        {"bin_total": (dims, total), "bin_events": (dims, events),
         "prob_sum": (dims, total * 0.3),
         "bin_lower": (("threshold", "altitude", "bin"), edges[:-1].reshape(1, 1, n_bin)),
         "bin_upper": (("threshold", "altitude", "bin"), edges[1:].reshape(1, 1, n_bin))},
        coords={"region": [1, 2], "day": np.arange(days.size), "bin": np.arange(n_bin),
                "threshold": [10], "altitude": ["all"],
                "month": ("day", days.month.values.astype(np.int8))})


def test_reliability_joins_the_days_of_both_years():
    d24 = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    d25 = pd.date_range("2025-01-01", "2025-09-30", freq="D")
    prev = _rel_store(0, d24, [0.0, 1e-4, 0.2])
    cur = _rel_store(1, d25, [0.0, 1e-4, 0.3])
    out = rolling.compose_reliability_store(prev, cur, rolling.Span(2025, 9))
    assert out.sizes["day"] == 92 + d25.size                 # Oct-Dec 2024 + Jan-Sep 2025
    want = int(prev["bin_total"].where(prev["month"] >= 10).sum()) + \
        int(cur["bin_total"].sum())
    assert int(out["bin_total"].sum()) == want
    # bin i groups the i-th band of each year: the outer edges of the two
    assert out["bin_lower"].values.ravel().tolist() == [0.0, 1e-4, 0.2]
    rel = curves.reliability_for(out, n_bootstraps=20)
    assert int(rel["bin_count"].sum()) == want


# ── the dashboard readers ──────────────────────────────────────────────────────────────
def _write_summary(root, metric, year, ds, lead=24):
    from ui.services.engine import transform_path

    path = transform_path("graphcast-idr", "precipitation", "imerg-gridded", metric,
                          str(year), lead, root=str(root))
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


def test_discovery_offers_the_12_months_for_mean_scores_only(tmp_path):
    from ui.services.engine import SummarySet, open_summary, rolling_span

    da = _daily_field(3)
    for year in (2024, 2025):
        _write_summary(tmp_path, "crps", year, _summary(da, year))
    corr = _summary(da, 2025)[["monthly_average"]].assign(
        annual_average=("time", np.zeros(3)))
    _write_summary(tmp_path, "pearsonr", 2025, corr)

    idx = SummarySet.discover(tmp_path).index
    rolled = idx[idx["year"] == rolling.LAST12]
    assert rolled["metric"].tolist() == ["crps"]
    assert rolled["leads"].iloc[0] == [24]

    span, prev, cur = rolling_span("graphcast-idr", "precipitation", "imerg-gridded",
                                   "crps", 24, root=tmp_path)
    assert span == rolling.Span(2025, 9) and prev.parent.parent.name == "2024"
    with open_summary("graphcast-idr", "precipitation", "imerg-gridded", "crps",
                      rolling.LAST12, 24, root=tmp_path) as ds:
        assert ds.attrs["rolling_window"] == "Oct 2024 – Sep 2025"
        want = float(da.sel(time=slice("2024-10-01", "2025-09-30")).mean("time").mean())
        assert ds["annual_average"].values.item() == pytest.approx(want, rel=1e-6)
    with pytest.raises(FileNotFoundError):
        open_summary("graphcast-idr", "precipitation", "imerg-gridded", "pearsonr",
                     rolling.LAST12, 24, root=tmp_path)

# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""The last 12 months of scored days, built at read time from two years' stored scores.

The pipeline scores calendar years: the test year Y grows as its truth is published, and
the year before (Y-1) is frozen once it has gone into training. Each day keeps the score
of the fit that existed before it was seen. The dashboard's default view is the **last 12
months** of those days: if Y is scored to month m, that is months m+1 … 12 of Y-1 and
1 … m of Y. Nothing is rescored to build it; it is assembled from what is on disk.

What can be assembled exactly:

- **mean scores** (CRPS, MAE, bias, SEEPS): the stored monthly means, each month taken
  from the year it belongs to, and the 12-month mean weighted by each month's number of
  scored days (``month_days``; files written before it existed fall back to the calendar
  length of the month, which is exact for a complete month);
- **ROC and cost-loss**: the by-region ROC counts carry a month axis, so a month is taken
  from its year and the counts summed, bit for bit;
- **reliability**: the by-region counts carry a day axis, so the days of both years are
  joined. Each year bins its probabilities into its own quantile bands, so the i-th point
  of the diagram groups the i-th band of each year. That is still an exact reliability
  point (mean forecast probability and observed frequency of a set of samples chosen by
  their probability), and its bootstrap interval resamples the joined days.

Not offered: the correlations (Pearson, Spearman). A year's per-cell correlation cannot
be rebuilt from monthly correlations, so they stay per calendar year.

Everything here is read-only: no function in this module writes to disk.
"""
from __future__ import annotations

import calendar as _calendar
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import xarray as xr

#: Year token of the view, as the dashboard's year selector carries it.
LAST12 = "last-12-months"
LABEL = "Last 12 months"
#: Summary metrics whose 12-month value is a day-weighted mean of monthly means.
MEAN_METRICS = frozenset({"crps", "mae", "bias", "seeps"})
ROC_COUNT_FIELDS = ("hits", "false_alarms", "misses", "correct_negatives")
MONTHS = tuple(range(1, 13))


def is_rolling(year) -> bool:
    return str(year) == LAST12


def year_label(year) -> str:
    """How a year token reads on screen."""
    return LABEL if is_rolling(year) else str(year)


def year_options(years: Iterable) -> list:
    """Year tokens for a selector: the 12-month view first, then newest year first."""
    years = list(dict.fromkeys(str(y) for y in years))
    return ([y for y in years if is_rolling(y)]
            + sorted((y for y in years if not is_rolling(y)), reverse=True))


def numeric_years(years: Iterable) -> list[int]:
    return sorted(int(y) for y in years if str(y).isdigit())


def _abbr(m: int) -> str:
    return _calendar.month_abbr[m]


@dataclass(frozen=True)
class Span:
    """The 12 months that end with month ``last_month`` of ``year``."""
    year: int
    last_month: int
    has_previous: bool = True

    @property
    def previous_months(self) -> tuple[int, ...]:
        """Months taken from ``year - 1``."""
        return tuple(range(self.last_month + 1, 13))

    @property
    def current_months(self) -> tuple[int, ...]:
        return tuple(range(1, self.last_month + 1))

    def year_of(self, month: int) -> int:
        return self.year if month <= self.last_month else self.year - 1

    def chronological(self) -> list[tuple[int, int]]:
        """The span's (year, month) pairs, oldest first: months ``last_month+1 … 12`` of
        the year before (when it was scored), then ``1 … last_month`` of ``year``. This is
        the order a monthly chart reads them in; the stored month axis is 1 … 12."""
        prev = [(self.year - 1, m) for m in self.previous_months] if self.has_previous else []
        return prev + [(self.year, m) for m in self.current_months]

    def month_labels(self) -> list[str]:
        """``chronological`` as chart labels with the year: ``Feb 24`` … ``Jan 25``."""
        return [f"{_abbr(m)} {y % 100:02d}" for y, m in self.chronological()]

    @property
    def label(self) -> str:
        if self.last_month == 12:
            return f"Jan–Dec {self.year}"
        return f"{_abbr(self.last_month + 1)} {self.year - 1} – {_abbr(self.last_month)} {self.year}"

    def note(self) -> str:
        """One line for the dashboard: which months, from which year's scores."""
        cur = len(self.current_months)
        if self.last_month == 12:
            return f"{self.label}: all 12 months from the {self.year} scores."
        if not self.has_previous:
            return (f"{self.label}: only {cur} month{'s' * (cur != 1)} so far: "
                    f"{self.year - 1} has not been scored.")
        prev = 12 - self.last_month
        return (f"{self.label}: {prev} month{'s' * (prev != 1)} from the {self.year - 1} "
                f"scores, {cur} from {self.year}. Each month keeps the score of the fit "
                f"its year was tested with.")


# ── which months a file has ────────────────────────────────────────────────────────────
def scored_months(ds: xr.Dataset) -> list[int]:
    """Months of a summary file that carry scores."""
    if "month_days" in ds:
        md = ds["month_days"]
        return [int(m) for m, n in zip(md["month"].values, md.values) if n > 0]
    ma = ds["monthly_average"]
    ma = ma.squeeze([d for d in ma.dims if d != "month" and ma.sizes[d] == 1])
    if "month" not in ma.dims:
        return []
    finite = np.isfinite(np.asarray(ma.values, dtype=float))
    if finite.ndim > 1:
        finite = finite.any(axis=tuple(range(1, finite.ndim)))
    return [int(m) for m, ok in zip(ma["month"].values, finite) if ok]


def span_for(year: int, months: Iterable[int], has_previous: bool) -> Optional[Span]:
    months = [int(m) for m in months]
    if not months:
        return None
    return Span(int(year), max(months), has_previous)


# ── mean scores ────────────────────────────────────────────────────────────────────────
def _month_weights(ds: Optional[xr.Dataset], year: int) -> xr.DataArray:
    """Scored days per month (1-12) of one summary file."""
    if ds is not None and "month_days" in ds:
        w = ds["month_days"].reindex(month=list(MONTHS), fill_value=0).astype(float)
        return w
    days = [_calendar.monthrange(year, m)[1] for m in MONTHS]
    return xr.DataArray(np.asarray(days, dtype=float), dims="month",
                        coords={"month": list(MONTHS)})


def _on_12_months(da: xr.DataArray) -> xr.DataArray:
    return da.reindex(month=list(MONTHS))


def _pick_months(cur: xr.DataArray, prev: Optional[xr.DataArray], span: Span) -> xr.DataArray:
    cur12 = _on_12_months(cur)
    from_cur = xr.DataArray(np.isin(MONTHS, span.current_months), dims="month",
                            coords={"month": list(MONTHS)})
    if prev is None:
        return cur12.where(from_cur)
    prev12 = _on_12_months(prev)
    return xr.where(from_cur, cur12, prev12, keep_attrs=True).transpose(*cur12.dims)


def _weighted_month_mean(da: xr.DataArray, w: xr.DataArray) -> xr.DataArray:
    ok = np.isfinite(da)
    num = (da.fillna(0.0) * w).sum("month")
    den = (w * ok).sum("month")
    return (num / den).where(den > 0)


def compose_summary(prev: Optional[xr.Dataset], cur: xr.Dataset, span: Span) -> xr.Dataset:
    """A summary file (same variables, same dims) for the 12 months of ``span``."""
    out = xr.Dataset(attrs=dict(cur.attrs))
    for name in ("monthly_average", "monthly_spatial_average", "monthly_average_by_altitude"):
        if name in cur:
            p = prev[name] if (prev is not None and name in prev) else None
            out[name] = _pick_months(cur[name], p, span)
            out[name].attrs = dict(cur[name].attrs)

    w_cur = _month_weights(cur, span.year)
    w_prev = _month_weights(prev, span.year - 1)
    in_cur = xr.DataArray(np.isin(MONTHS, span.current_months), dims="month",
                          coords={"month": list(MONTHS)})
    w = xr.where(in_cur, w_cur, w_prev if prev is not None else 0.0)
    out["month_days"] = w.astype(np.int32)
    out["month_days"].attrs["long_name"] = "scored days per month in the 12-month view"

    maps = out["monthly_spatial_average"]
    annual_map = _weighted_month_mean(maps, w)
    spatial = [d for d in annual_map.dims]
    year_coord = {"year": [span.year]}
    out["annual_spatial_average"] = annual_map.expand_dims(year_coord).transpose(
        *cur["annual_spatial_average"].dims)
    out["annual_spatial_average"].attrs = dict(cur["annual_spatial_average"].attrs)
    out["annual_average"] = annual_map.mean(spatial, skipna=True).expand_dims(year_coord)
    out["annual_average"].attrs = dict(cur["annual_average"].attrs)

    if "altitude_band" in cur:
        out["altitude_band"] = cur["altitude_band"]
        if "annual_average_by_altitude" in cur:
            band = cur["altitude_band"]
            labels = cur["altitude"].values
            per_band = [annual_map.where(band == i).mean(spatial, skipna=True)
                        for i in range(len(labels))]
            ab = xr.concat(per_band, dim="altitude").assign_coords(altitude=labels)
            out["annual_average_by_altitude"] = ab.expand_dims(year_coord).transpose(
                *cur["annual_average_by_altitude"].dims)
            out["annual_average_by_altitude"].attrs = dict(
                cur["annual_average_by_altitude"].attrs)
    if "altitude" in cur.coords:
        out["altitude"].attrs = dict(cur["altitude"].attrs)

    out.attrs.update(rolling_window=span.label, rolling_note=span.note(),
                     rolling_previous_months=",".join(map(str, span.previous_months)),
                     rolling_current_year=span.year)
    return out


# ── threshold-curve count stores ───────────────────────────────────────────────────────
def compose_roc_store(prev: Optional[xr.Dataset], cur: xr.Dataset, span: Span) -> xr.Dataset:
    """The by-region ROC counts of the 12 months: each month from its own year."""
    out = cur.copy()
    from_prev = cur["month"].isin(list(span.previous_months))
    for name in ROC_COUNT_FIELDS:
        c = cur[name]
        if prev is None:
            p = xr.zeros_like(c)
        else:
            p = prev[name].reindex(region=cur["region"].values, fill_value=0)
        out[name] = xr.where(from_prev, p, c).astype(c.dtype).transpose(*c.dims)
    out.attrs.update(rolling_window=span.label, rolling_note=span.note())
    return out


def compose_reliability_store(prev: Optional[xr.Dataset], cur: xr.Dataset,
                              span: Span) -> xr.Dataset:
    """The by-region reliability counts of the 12 months: the days of both years, joined.

    Bin i of the result groups the i-th probability band of each year, so the edges are
    the outer edges of the two.
    """
    counts = ("bin_total", "bin_events", "prob_sum")
    keep_cur = np.isin(cur["month"].values, span.current_months)
    parts = [cur[list(counts)].isel(day=np.flatnonzero(keep_cur))]
    lower, upper = cur["bin_lower"], cur["bin_upper"]
    if prev is not None:
        keep_prev = np.isin(prev["month"].values, span.previous_months)
        p = prev[list(counts)].isel(day=np.flatnonzero(keep_prev))
        p = p.reindex(region=cur["region"].values, fill_value=0)
        parts.insert(0, p)
        lower = np.minimum(lower, prev["bin_lower"])
        upper = np.maximum(upper, prev["bin_upper"])
    joined = xr.concat(parts, dim="day")
    joined = joined.assign_coords(day=np.arange(joined.sizes["day"]))
    out = joined.assign(bin_lower=lower, bin_upper=upper)
    out.attrs = dict(cur.attrs)
    out.attrs.update(rolling_window=span.label, rolling_note=span.note(),
                     binning=cur.attrs.get("binning", "") +
                     "; 12-month view: bin i groups the i-th band of each year")
    return out

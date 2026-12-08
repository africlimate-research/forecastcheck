"""Self-contained discovery + loading of annual/monthly summaries (vendored, light).

Replaces the former external engine. Provides exactly what the dashboard needs:
the result-path scheme, ``open_summary`` to load one run's summary, ``SummarySet.discover``
to build a faceted index of scalar-metric runs, and ``kind_of`` for the variable kind.
On-disk layout:
``{root}/{forecast}/{native_var}/{product}/{target}/{metric}/{year}/annual_monthly_averages/{lead}h.nc``.

The dashboard's ``target`` facet is the **truth-source token** — ``{product}-{target}``,
e.g. ``rfe-gridded`` — because those are two path segments but one dropdown.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import xarray as xr

from ui.backend.nc_io import read_dataset
from verification import rolling as _rolling
from verification.store import (TRANSFORM_SUBDIR, facet_relpath,
                                parse_facet_relpath, split_truth_source,
                                truth_source)

# TRANSFORM_SUBDIR and the lead-file pattern are re-exported from verification.store,
# which owns the on-disk scheme. They used to be declared here as well, so the writer
# and the two readers each had their own copy of the same four facts.
LEAD_FILE_RE = re.compile(r"^(\d+)h\.nc$")
RUN_KEYS = ("forecast", "native_var", "target", "metric", "year")
KNOWN_METRICS = {"mae", "crps", "seeps", "rmse", "bias", "pearsonr", "spearmanr", "acc"}
_INDEX_COLUMNS = (*RUN_KEYS, "leads", "target_kind")


def kind_of(native_var: str) -> str:
    """Map a native variable name to its display kind: Tmax / Tmin / precip / unknown."""
    n = native_var.lower()
    if "tmax" in n or "temperature_max" in n or n.endswith("_max"):
        return "Tmax"
    if "tmin" in n or "temperature_min" in n or n.endswith("_min"):
        return "Tmin"
    if "precip" in n or n in ("tp", "rfe", "rfe_merged"):
        return "precip"
    return "unknown"


def transform_path(forecast, native_var, target, metric, year, lead, *, root=None) -> str:
    """Path of the annual/monthly summary file for one run + lead.

    ``target`` is a **truth-source token** (``chirts-gridded``, ``era5-gridded``) — the product and the data shape joined, because on disk they are
    two segments but the dashboard's facet is one string. The segment order comes from
    :func:`verification.store.facet_relpath` — the same function the pipeline writes
    through — so the reader cannot drift from the writer.
    """
    product, target_kind = split_truth_source(target)
    base = Path(str(root) if root is not None else ".")
    return str(base / facet_relpath(
        model=forecast, variable=native_var, product=product, target=target_kind,
        metric=metric, year=year, lead=lead, subdir=TRANSFORM_SUBDIR))


def parse_transform_path(path, root) -> Optional[dict]:
    """Parse a summary file path under ``root`` into its run tokens + lead, or None.

    Only the scalar summaries qualify: a file must sit under the transform subdir and
    carry no region or season segment, which is what keeps this family disjoint from the
    curve diagnostics that :mod:`ui.services.threshold_data` indexes.
    """
    got = parse_facet_relpath(path, root)
    if got is None or got["subdir"] != TRANSFORM_SUBDIR:
        return None
    if got["region"] is not None or got["season"] is not None:
        return None
    return {"forecast": got["model"], "native_var": got["variable"],
            "target": truth_source(got["product"], got["target"]),
            "metric": got["metric"],
            "year": got["year"], "lead": got["lead"]}


def open_summary(forecast, native_var, target, metric, year, lead, *, root=None) -> xr.Dataset:
    """Open the annual/monthly summary Dataset for one run + lead.

    Checks the path exists first and raises FileNotFoundError before touching the netCDF
    backend — otherwise the h5 backend dumps its C error stack to stderr for missing leads
    (the prewarm probes canonical leads a run may not have).

    ``year`` may be the last-12-months token (:data:`verification.rolling.LAST12`): the
    summary is then assembled from the latest scored year and the one before.
    """
    if _rolling.is_rolling(year):
        return open_rolling_summary(forecast, native_var, target, metric, lead, root=root)
    path = transform_path(forecast, native_var, target, metric, year, lead,
                          root=str(root) if root is not None else None)
    if not Path(path).exists():
        raise FileNotFoundError(path)
    return read_dataset(path)


def _classify_target_kind(target_name: str, summary_file: Path) -> str:
    """Whether a truth source is gridded or station data.

    Read straight off the token, because the path now *states* the shape in its own
    segment, so no summary file has to be opened at dashboard startup.

    The dims fallback survives only for a token this build cannot split, so an
    unrecognised tree degrades to "unknown" rather than vanishing from the menus.
    """
    try:
        return split_truth_source(target_name)[1]
    except ValueError:
        pass
    try:
        dims = set(read_dataset(summary_file).dims)
    except Exception:
        return "unknown"
    if "station" in dims:
        return "station"
    if {"lat", "lon"} <= dims or {"latitude", "longitude"} <= dims:
        return "gridded"
    return "unknown"


def _summary_years(forecast, native_var, target, metric, lead, root) -> dict[int, Path]:
    """{year: summary file} of one run + lead, numeric years only."""
    probe = Path(transform_path(forecast, native_var, target, metric, "0000", lead,
                                root=str(root) if root is not None else None))
    metric_dir, tail = probe.parents[2], probe.relative_to(probe.parents[1])
    if not metric_dir.is_dir():
        return {}
    out = {}
    for ydir in metric_dir.iterdir():
        if ydir.name.isdigit() and (ydir / tail).exists():
            out[int(ydir.name)] = ydir / tail
    return out


def rolling_span(forecast, native_var, target, metric, lead, *, root=None):
    """(span, previous-year file, latest-year file) of the 12-month view, or None."""
    years = _summary_years(forecast, native_var, target, metric, lead, root)
    if not years:
        return None
    latest = max(years)
    prev_path = years.get(latest - 1)
    months = _scored_months_cached(str(years[latest]), _mtime(years[latest]))
    span = _rolling.span_for(latest, months, prev_path is not None)
    if span is None:
        return None
    return span, prev_path, years[latest]


@lru_cache(maxsize=256)
def _scored_months_cached(path: str, mtime: float) -> tuple:
    return tuple(_rolling.scored_months(read_dataset(path)))


def _mtime(path) -> float:
    return Path(path).stat().st_mtime if path is not None else 0.0


@lru_cache(maxsize=128)
def _compose_cached(prev_path, prev_mtime, cur_path, cur_mtime, year, last_month, has_prev):
    span = _rolling.Span(year, last_month, has_prev)
    prev = read_dataset(prev_path) if (prev_path and span.previous_months) else None
    return _rolling.compose_summary(prev, read_dataset(cur_path), span)


def open_rolling_summary(forecast, native_var, target, metric, lead, *, root=None) -> xr.Dataset:
    """The last-12-months summary of one run + lead (see :mod:`verification.rolling`)."""
    if metric not in _rolling.MEAN_METRICS:
        raise FileNotFoundError(f"no 12-month view for {metric}")
    got = rolling_span(forecast, native_var, target, metric, lead, root=root)
    if got is None:
        raise FileNotFoundError(transform_path(forecast, native_var, target, metric,
                                               _rolling.LAST12, lead, root=root))
    span, prev_path, cur_path = got
    ds = _compose_cached(str(prev_path) if prev_path else None, _mtime(prev_path),
                         str(cur_path), _mtime(cur_path),
                         span.year, span.last_month, span.has_previous)
    return ds.copy()


def _rolling_rows(rows) -> list[dict]:
    """One last-12-months row per run of a mean metric, with its latest year's leads."""
    latest: dict = {}
    for row in rows:
        if row["metric"] not in _rolling.MEAN_METRICS or not str(row["year"]).isdigit():
            continue
        key = (row["forecast"], row["native_var"], row["target"], row["metric"])
        if key not in latest or int(row["year"]) > int(latest[key]["year"]):
            latest[key] = row
    return [{**row, "year": _rolling.LAST12} for row in latest.values()]


@dataclass(frozen=True)
class SummarySet:
    """The set of discovered scalar-metric runs, exposed as a faceted index."""

    rows: tuple

    @classmethod
    def discover(cls, root: Union[Path, str, None] = None) -> "SummarySet":
        """Scan ``root`` for ``annual_monthly_averages/*h.nc`` summaries of known metrics."""
        root_path = Path(root) if root is not None else Path(".")
        if not root_path.exists():
            return cls(rows=())
        by_run: dict = {}
        sample: dict = {}
        for nc in sorted(root_path.rglob(f"{TRANSFORM_SUBDIR}/*h.nc")):
            idx = parse_transform_path(nc, root_path)
            if idx is None or idx["metric"] not in KNOWN_METRICS:
                continue
            key = tuple(idx[k] for k in RUN_KEYS)
            by_run.setdefault(key, set()).add(idx["lead"])
            sample.setdefault(key, nc)
        rows = []
        for key, leads in by_run.items():
            row = dict(zip(RUN_KEYS, key))
            row["leads"] = sorted(leads)
            row["target_kind"] = _classify_target_kind(row["target"], sample[key])
            rows.append(row)
        rows += _rolling_rows(rows)
        return cls(rows=tuple(sorted(rows, key=lambda r: tuple(r[k] for k in RUN_KEYS))))

    @property
    def index(self) -> pd.DataFrame:
        """The discovered runs as a DataFrame (one row per run, with its lead list)."""
        if not self.rows:
            return pd.DataFrame(columns=list(_INDEX_COLUMNS))
        return pd.DataFrame(list(self.rows))

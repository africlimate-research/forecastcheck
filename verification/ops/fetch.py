"""Download a truth's days from its provider and cut them to our grid (change P).

The operational runner has no copy of the current year's truth: it downloads each day
from the provider's public server once that day is published, and appends it to the
year's file, in the same format as the harmonised files handed over with the archive.

- IMERG Late daily (NASA GES DISC, GPM_3IMERGDL V07): one file per day, mm/day on a
  global 0.1 deg grid, (time, lon, lat). Read through GES DISC's OPeNDAP server, which
  returns only our cells (~60 KB instead of 27 MB); a full download is the fallback.
  Needs an Earthdata login in ~/.netrc (machine urs.earthdata.nasa.gov). Stored as
  mm/hr like the archive (the day's mean rate: mm/day / 24).
- CHIRTS-ERA5 Tmax daily (UCSB CHC): one GeoTIFF per day, deg C on a 0.05 deg grid,
  -9999 over the sea. A month's days are published together, about the 6th of the next
  month. The server refuses bursts of range requests (HTTP 429), so each file is
  downloaded whole (26 MB), cut, then deleted.

The archive file of an earlier year is the template: its cells, variable name, units,
attributes and encoding are copied, so the pipeline cannot tell a downloaded year from
a handed-over one.
"""
from __future__ import annotations

import csv
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

IMERG_HOST = "https://gpm1.gesdisc.eosdis.nasa.gov"
IMERG_DIR = "GPM_L3/GPM_3IMERGDL.07/{y:04d}/{m:02d}/"
CHIRTS_URL = ("https://data.chc.ucsb.edu/experimental/CHIRTS-ERA5/tmax/tifs/daily/{y:04d}/"
              "CHIRTS-ERA5.daily_Tmax.{y:04d}.{m:02d}.{d:02d}.tif")
#: IMERG's global grid: cell centres -89.95 … 89.95 and -179.95 … 179.95, every 0.1 deg.
IMERG_LAT0, IMERG_LON0, IMERG_STEP = -89.95, -179.95, 0.1
CHIRTS_NODATA = -9999.0
#: the truths this module can download
SOURCES = {"imerg": "IMERG Late daily V07 (NASA GES DISC)",
           "chirts": "CHIRTS-ERA5 daily Tmax (UCSB CHC)"}
TOL = 1e-3                     # degrees: a downloaded cell must sit on a template cell


class NotPublished(Exception):
    """The provider has not published this day yet."""


class Unreachable(Exception):
    """The provider's server did not answer (network, rate limit, outage): try later."""


@dataclass(frozen=True)
class Template:
    """What a downloaded year must look like: an archive year of the same truth."""
    var: str
    lat: np.ndarray
    lon: np.ndarray
    var_attrs: dict
    var_encoding: dict
    time_encoding: dict
    attrs: dict

    @classmethod
    def from_file(cls, path: Path, var: str | None = None) -> "Template":
        with xr.open_dataset(path) as ds:
            name = var if var and var in ds else list(ds.data_vars)[0]
            keep = ("zlib", "complevel", "shuffle", "dtype", "_FillValue")
            enc = {k: v for k, v in ds[name].encoding.items() if k in keep}
            tenc = {k: v for k, v in ds["time"].encoding.items()
                    if k in ("units", "calendar", "dtype")}
            return cls(name, ds["lat"].values.copy(), ds["lon"].values.copy(),
                       dict(ds[name].attrs), enc, tenc, dict(ds.attrs))


# ── HTTP ────────────────────────────────────────────────────────────────────────────────
def session():
    """A requests session; Earthdata credentials come from ~/.netrc (never read here)."""
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = "forecastcheck-ops"
    return s


def _get(http, url, **kw):
    """GET with a few retries on 429/5xx and network errors. 404 → NotPublished."""
    import requests
    for attempt in range(4):
        try:
            r = http.get(url, timeout=kw.pop("timeout", 180), **kw)
        except requests.RequestException as e:
            if attempt == 3:
                raise Unreachable(f"{url}: {e.__class__.__name__}") from e
            time.sleep(5 * 2 ** attempt)
            continue
        if r.status_code == 404:
            raise NotPublished(url)
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(10 * 2 ** attempt)
            continue
        if r.status_code in (401, 403):
            raise PermissionError(f"{r.status_code} on {url}: check the Earthdata login "
                                  "in ~/.netrc (machine urs.earthdata.nasa.gov)")
        if r.status_code in (429, 500, 502, 503, 504):
            raise Unreachable(f"{url}: HTTP {r.status_code}")
        r.raise_for_status()
        return r
    raise Unreachable(f"gave up on {url}")


# ── IMERG Late ──────────────────────────────────────────────────────────────────────────
def imerg_pick(names, day: date) -> str | None:
    """The day's file among a folder's names: the highest version (V07B, V07C …)."""
    pat = re.compile(rf"3B-DAY-L\.MS\.MRG\.3IMERG\.{day:%Y%m%d}-S000000-E235959\.(V\w+)\.nc4$")
    hits = sorted((m.group(1), n) for n in names if (m := pat.match(n)))
    return hits[-1][1] if hits else None


def imerg_index(lat: np.ndarray, lon: np.ndarray) -> tuple[int, int, int, int]:
    """IMERG array indices (lat0, lat1, lon0, lon1), inclusive, covering the cells."""
    i = np.rint((np.asarray(lat) - IMERG_LAT0) / IMERG_STEP).astype(int)
    j = np.rint((np.asarray(lon) - IMERG_LON0) / IMERG_STEP).astype(int)
    return int(i.min()), int(i.max()), int(j.min()), int(j.max())


def _cut(da: xr.DataArray, tpl: Template) -> np.ndarray:
    """Values on the template's cells, (lat, lon); fails if a cell is missing."""
    da = da.sortby("lat").sortby("lon")
    out = da.sel(lat=tpl.lat, lon=tpl.lon, method="nearest", tolerance=TOL)
    return out.transpose("lat", "lon").values.astype(np.float32)


class Fetcher:
    """Downloads single days. ``http`` is anything with ``get(url, timeout=…)``."""

    def __init__(self, workdir: Path, http=None):
        self.workdir = Path(workdir)
        self.http = http if http is not None else session()
        self._listing: dict[tuple[int, int], list[str]] = {}
        self.bytes = 0

    # IMERG
    def imerg_name(self, day: date) -> str:
        key = (day.year, day.month)
        name = imerg_pick(self._listing.get(key, []), day)
        if name is None:                       # list (again: the day may be new)
            url = f"{IMERG_HOST}/data/{IMERG_DIR.format(y=day.year, m=day.month)}"
            try:
                html = _get(self.http, url).text
            except NotPublished:
                raise NotPublished(f"IMERG Late {day}: no folder yet") from None
            self._listing[key] = re.findall(r'href="([^"/]+\.nc4)"', html)
            name = imerg_pick(self._listing[key], day)
        if name is None:
            raise NotPublished(f"IMERG Late {day}")
        return name

    def imerg_day(self, day: date, tpl: Template) -> np.ndarray:
        """One day of IMERG Late on the template's cells, in mm/hr."""
        name = self.imerg_name(day)
        folder = IMERG_DIR.format(y=day.year, m=day.month)
        i0, i1, j0, j1 = imerg_index(tpl.lat, tpl.lon)
        sub = (f"{IMERG_HOST}/opendap/{folder}{name}.nc4?precipitation[0:0][{j0}:{j1}]"
               f"[{i0}:{i1}],lat[{i0}:{i1}],lon[{j0}:{j1}],time[0:0]")
        try:
            mmday = self._open_cut(sub, "precipitation", tpl)
        except (NotPublished, PermissionError):
            raise
        except Exception:                      # OPeNDAP down or changed: whole file
            time.sleep(5)
            mmday = self._open_cut(f"{IMERG_HOST}/data/{folder}{name}", "precipitation",
                                   tpl)
        return mmday / np.float32(24.0)

    def _open_cut(self, url, var, tpl) -> np.ndarray:
        r = _get(self.http, url)
        body = r.content
        if not body.startswith(b"\x89HDF") and not body.startswith(b"CDF"):
            raise ValueError(f"not a netCDF file: {url}")   # e.g. a login page
        self.bytes += len(body)
        self.workdir.mkdir(parents=True, exist_ok=True)
        tmp = self.workdir / f"dl_{os.getpid()}.nc"
        tmp.write_bytes(body)
        try:
            with xr.open_dataset(tmp) as ds:
                da = ds[var]
                if "time" in da.dims:
                    da = da.isel(time=0)
                return _cut(da.load(), tpl)
        finally:
            tmp.unlink(missing_ok=True)

    # CHIRTS-ERA5
    def chirts_day(self, day: date, tpl: Template) -> np.ndarray:
        """One day of CHIRTS-ERA5 Tmax on the template's cells, in deg C."""
        import rasterio
        from rasterio.windows import from_bounds
        url = CHIRTS_URL.format(y=day.year, m=day.month, d=day.day)
        r = _get(self.http, url)
        self.bytes += len(r.content)
        self.workdir.mkdir(parents=True, exist_ok=True)
        tmp = self.workdir / f"dl_{os.getpid()}.tif"
        tmp.write_bytes(r.content)
        try:
            with rasterio.open(tmp) as src:
                half = abs(src.transform.a)
                w = from_bounds(tpl.lon.min() - half, tpl.lat.min() - half,
                                tpl.lon.max() + half, tpl.lat.max() + half,
                                src.transform).round_offsets().round_lengths()
                a = src.read(1, window=w, boundless=True,
                             fill_value=CHIRTS_NODATA).astype(np.float32)
                tr = src.window_transform(w)
        finally:
            tmp.unlink(missing_ok=True)
        a[a <= CHIRTS_NODATA + 1] = np.nan
        lat = tr.f + tr.e * (np.arange(a.shape[0]) + 0.5)
        lon = tr.c + tr.a * (np.arange(a.shape[1]) + 0.5)
        return _cut(xr.DataArray(a, dims=("lat", "lon"),
                                 coords={"lat": lat, "lon": lon}), tpl)

    def day(self, truth: str, day: date, tpl: Template) -> np.ndarray:
        if truth == "imerg":
            return self.imerg_day(day, tpl)
        if truth == "chirts":
            return self.chirts_day(day, tpl)
        raise ValueError(f"no online source for truth {truth!r}")


# ── one year's file ─────────────────────────────────────────────────────────────────────
@dataclass
class FetchResult:
    last: date | None          # last day held after the update
    ndays: int                 # days held
    new: int                   # days downloaded now
    mb: float
    seconds: float
    stopped: str = ""          # why it stopped before ``upto`` ("" = reached it)


def held_days(path: Path) -> list[date]:
    if not path.exists() or path.is_symlink():
        return []
    with xr.open_dataset(path) as ds:
        return [pd.Timestamp(t).date() for t in ds["time"].values]


def _write(path: Path, days: list[date], values: list[np.ndarray], tpl: Template,
           truth: str, year: int) -> None:
    data = np.stack(values).astype(np.float32)
    da = xr.DataArray(data, dims=("time", "lat", "lon"),
                      coords={"time": pd.to_datetime(days), "lat": tpl.lat, "lon": tpl.lon},
                      attrs=tpl.var_attrs, name=tpl.var)
    ds = da.to_dataset()
    attrs = dict(tpl.attrs)
    for k in ("title",):
        if k in attrs:
            attrs[k] = re.sub(r"\b(19|20)\d\d\b", str(year), str(attrs[k]))
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    attrs["source"] = SOURCES[truth]
    attrs["history"] = (f"{stamp} verification/ops/fetch.py: downloaded day by day from "
                        f"{SOURCES[truth]}, cut to the archive's cells; format copied "
                        f"from the archive file")
    ds.attrs = attrs
    tenc = dict(tpl.time_encoding)
    if re.match(r"days since \d{4}-01-01", str(tenc.get("units", ""))) and \
            not str(tenc["units"]).startswith("days since 1980"):
        tenc["units"] = f"days since {year}-01-01 00:00:00"
    venc = {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32",
            "_FillValue": np.float32(np.nan), **tpl.var_encoding}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    ds.to_netcdf(tmp, encoding={tpl.var: venc, "time": tenc})
    os.replace(tmp, path)


def update_truth_year(truth: str, year: int, upto: date | None, dst: Path,
                      tpl: Template, fetcher: Fetcher, log_csv: Path | None = None,
                      max_new: int | None = None) -> FetchResult:
    """Bring ``dst`` (the year's truth) up to ``upto``: keep what it holds, download the
    missing days in order, stop at the first one not yet published. Append-only."""
    t0, b0 = time.time(), fetcher.bytes
    have = held_days(dst)
    if dst.is_symlink():                       # never write through a link to the archive
        dst.unlink()
    values: list[np.ndarray] = []
    if have:
        with xr.open_dataset(dst) as ds:
            arr = ds[tpl.var].transpose("time", "lat", "lon").values
            values = [arr[k] for k in range(arr.shape[0])]
    days = list(have)
    nxt = (have[-1] + timedelta(days=1)) if have else date(year, 1, 1)
    stop = min(upto, date(year, 12, 31)) if upto else None
    new, why = 0, ""
    while stop is not None and nxt <= stop:
        if max_new is not None and new >= max_new:
            why = f"stopped after {max_new} days"
            break
        try:
            v = fetcher.day(truth, nxt, tpl)
        except NotPublished:
            why = f"{nxt} not published yet"
            break
        except Unreachable as e:               # keep what we have; the next call resumes
            why = f"{nxt}: server unreachable ({e}); retried next time"
            break
        days.append(nxt)
        values.append(v)
        new += 1
        if log_csv is not None:
            _log(log_csv, truth, nxt, v, time.time() - t0)
        if new % 7 == 0:                       # a long catch-up survives an interruption
            _write(dst, days, values, tpl, truth, year)
        nxt += timedelta(days=1)
    if new:
        _write(dst, days, values, tpl, truth, year)
    return FetchResult(days[-1] if days else None, len(days), new,
                       round((fetcher.bytes - b0) / 1e6, 2), round(time.time() - t0, 1),
                       why)


def _log(path: Path, truth: str, day: date, v: np.ndarray, elapsed: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["fetched_utc", "truth", "day", "cells_valid", "mean", "elapsed_s"])
        ok = np.isfinite(v)
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), truth,
                    day.isoformat(), int(ok.sum()),
                    round(float(v[ok].mean()), 4) if ok.any() else "", round(elapsed, 1)])

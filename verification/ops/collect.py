# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""Collect the Harmonizer's real-time forecasts into ForecastCheck's yearly files.

The Harmonizer (Local_Harmonizer ``forecast.py``) runs on its own, once per 00z run,
in its own environment, and drops one file per run, variable and lead into a shared
folder (its ``--local-out``)::

    {drop}/{engine}/raw/imerg/precipitation/2026/ifs/20260108_24h.nc
    {drop}/{engine}/raw/gridded/temperature_2m_max/2026/ifs/20260108_24h.nc
    {drop}/.published/ifs/2026-01-08          # empty: the run finished (exit 0)

ForecastCheck never calls it. At each step it takes the finished runs dated no later
than ``upto`` (the simulated date, or today in operation) that its yearly files do not
hold yet, and adds them, renamed to its own layout::

    {dest}/forecast/gridded/precipitation/2026/ifs/24h.nc

A dated file is a yearly file with one ``time``: same grid, variable, units and lead,
so adding a run is a join along ``time``. The yearly file's times are the ledger of
what was collected; a run is taken once, and only once its done marker exists, so a
run still being written is never read.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

#: ForecastCheck variable → where the Harmonizer publishes it for Tanzania (rain on
#: IMERG's own cells, temperature on CHIRTS's).
DROP_PATHS = {"precipitation": "raw/imerg/precipitation",
              "temperature_max": "raw/gridded/temperature_2m_max"}
DATED = re.compile(r"^(\d{8})_(\d+)h\.nc$")


@dataclass
class Collected:
    runs: dict = field(default_factory=dict)      # model → new runs taken
    held_to: dict = field(default_factory=dict)   # model → last run held (ISO), or ""
    files: int = 0
    seconds: float = 0.0

    @property
    def total(self) -> int:
        return sum(self.runs.values())


def finished_runs(drop: Path, model: str, upto: date) -> list[date]:
    """The runs of ``model`` the Harmonizer finished, dated no later than ``upto``."""
    marks = drop / ".published" / model
    out = []
    for p in marks.glob("*") if marks.is_dir() else ():
        try:
            d = date.fromisoformat(p.name)
        except ValueError:
            continue
        if d <= upto:
            out.append(d)
    return sorted(out)


def _held(path: Path) -> set:
    if not path.exists():
        return set()
    with xr.open_dataset(path) as ds:
        return {np.datetime64(t, "D").astype(object) for t in ds["time"].values}


def _append(dest: Path, news: list[Path], model: str) -> int:
    """Join the dated files ``news`` onto the yearly file ``dest`` (created if absent),
    atomically. Returns the number of times written in all."""
    parts = []
    if dest.exists():
        with xr.open_dataset(dest) as ds:
            parts.append(ds.load())
    for p in news:
        with xr.open_dataset(p) as ds:
            parts.append(ds.load())
    out = xr.concat(parts, dim="time", data_vars="minimal", coords="minimal",
                    compat="override", combine_attrs="override")
    _, keep = np.unique(out["time"].values, return_index=True)
    out = out.isel(time=np.sort(keep)).sortby("time")
    out.attrs.pop("init_time", None)
    out.attrs["days_published"] = int(out.sizes["time"])
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    note = f"{stamp}: +{len(news)} {model} run(s) collected from the Harmonizer's drop"
    out.attrs["history"] = (out.attrs.get("history", "") + "\n" + note).strip()
    var = list(out.data_vars)
    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in var}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    out.to_netcdf(tmp, encoding=enc)
    os.replace(tmp, dest)
    return int(out.sizes["time"])


def collect(drop: Path, dest: Path, models, lead_days, upto: date,
            engine: str = "TMA-local-engine", variables=tuple(DROP_PATHS)) -> Collected:
    """Add every finished run dated ≤ ``upto`` that ``dest`` does not hold yet."""
    t0 = time.time()
    res = Collected()
    for model in models:
        runs = finished_runs(drop, model, upto)
        taken = set()
        for var in variables:
            for day in lead_days:
                h = int(day) * 24
                for year in sorted({d.year for d in runs}):
                    target = dest / "forecast" / "gridded" / var / str(year) / model / f"{h}h.nc"
                    held = _held(target)
                    src = drop / engine / DROP_PATHS[var] / str(year) / model
                    news = [(d, src / f"{d:%Y%m%d}_{h}h.nc") for d in runs
                            if d.year == year and d not in held]
                    news = [(d, p) for d, p in news if p.exists()]
                    if not news:
                        continue
                    _append(target, [p for _, p in news], model)
                    res.files += 1
                    taken |= {d for d, _ in news}
        res.runs[model] = len(taken)
        res.held_to[model] = runs[-1].isoformat() if runs else ""
    res.seconds = round(time.time() - t0, 1)
    return res

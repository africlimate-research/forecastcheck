"""Cut a truth year down to the days published by a date."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import xarray as xr


def last_valid_day(ds: xr.Dataset, var: str) -> date | None:
    """The last day with any value in ``var``: a product can stop before its file ends
    (IMERG V07B Final: 30 Sep 2025, the rest of 2025 stored as NaN)."""
    da = ds[var]
    space = [d for d in da.dims if d != "time"]
    ok = da.notnull().any(space).values
    if not ok.any():
        return None
    return pd.Timestamp(da["time"].values[np.flatnonzero(ok)[-1]]).date()


def truncate(ds: xr.Dataset, last: date | None) -> xr.Dataset:
    """The days up to and including ``last`` (none when ``last`` is None)."""
    if last is None:
        return ds.isel(time=slice(0, 0))
    return ds.sel(time=slice(None, pd.Timestamp(last)))

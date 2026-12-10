"""Online truth (change P): picking the provider's file, cutting it to our cells, the
append-only yearly file, and the clock of --step. No network: a fake HTTP layer."""
import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from verification.ops import calendar as cal
from verification.ops import fetch

# A small piece of IMERG's grid, ascending, like the archive's Tanzania file.
LAT = np.round(np.arange(-1.95, -1.45, 0.1), 2)       # 5 cells
LON = np.round(np.arange(30.05, 30.75, 0.1), 2)       # 7 cells


class Resp:
    def __init__(self, status=200, content=b"", text=""):
        self.status_code, self.content, self.text = status, content, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeHTTP:
    """Serves an IMERG folder listing and OPeNDAP subsets for the days in ``published``."""

    def __init__(self, tmp, published, version="V07B", fail=()):
        self.tmp, self.published, self.version, self.fail = tmp, published, version, fail
        self.urls = []

    def name(self, d):
        return f"3B-DAY-L.MS.MRG.3IMERG.{d:%Y%m%d}-S000000-E235959.{self.version}.nc4"

    def get(self, url, timeout=None):
        self.urls.append(url)
        if any(f in url for f in self.fail):
            return Resp(503)
        if url.endswith("/"):                                  # the month's folder
            names = [self.name(d) for d in self.published]
            return Resp(text="".join(f'<a href="{n}">{n}</a>' for n in names))
        day = next((d for d in self.published if f"{d:%Y%m%d}" in url), None)
        if day is None:
            return Resp(404)
        # IMERG layout: (time, lon, lat), mm/day; value = 24 * (day + lat index)
        vals = np.array([[24.0 * (day.day + i) for i in range(len(LAT))] for _ in LON],
                        dtype=np.float32)[None]
        ds = xr.Dataset({"precipitation": (("time", "lon", "lat"), vals)},
                        coords={"time": [pd.Timestamp(day)], "lon": LON.astype(np.float32),
                                "lat": LAT})
        p = self.tmp / "served.nc"
        ds.to_netcdf(p)
        return Resp(content=p.read_bytes())


@pytest.fixture
def template(tmp_path):
    days = pd.date_range("2024-01-01", periods=3)
    ds = xr.Dataset({"precipitation": (("time", "lat", "lon"),
                                       np.zeros((3, len(LAT), len(LON)), np.float32),
                                       {"units": "mm/hr", "long_name": "IMERG"})},
                    coords={"time": days, "lat": LAT, "lon": LON},
                    attrs={"title": "Tanzania IMERG daily rainfall 2024"})
    p = tmp_path / "2024.nc"
    ds.to_netcdf(p, encoding={"time": {"units": "days since 2024-01-01 00:00:00"}})
    return fetch.Template.from_file(p, "precipitation")


# ── picking and indexing ────────────────────────────────────────────────────────────────
def test_the_highest_version_of_the_day_is_picked():
    names = [f"3B-DAY-L.MS.MRG.3IMERG.20261206-S000000-E235959.{v}.nc4"
             for v in ("V07B", "V07C")]
    names.append("3B-DAY-L.MS.MRG.3IMERG.20261207-S000000-E235959.V07C.nc4")
    assert fetch.imerg_pick(names, date(2026, 12, 6)).endswith("V07C.nc4")
    assert fetch.imerg_pick(names, date(2026, 12, 8)) is None


def test_imerg_indices_of_tanzania():
    i0, i1, j0, j1 = fetch.imerg_index(np.array([-12.75, 0.05]), np.array([28.35, 41.45]))
    assert (i0, i1, j0, j1) == (772, 900, 2083, 2214)      # as read on GES DISC


# ── one day ─────────────────────────────────────────────────────────────────────────────
def test_imerg_day_is_cut_to_our_cells_in_mm_per_hour(tmp_path, template):
    http = FakeHTTP(tmp_path, [date(2025, 1, 2)])
    v = fetch.Fetcher(tmp_path / "w", http).imerg_day(date(2025, 1, 2), template)
    assert v.shape == (len(LAT), len(LON))
    np.testing.assert_allclose(v[:, 0], [2 + i for i in range(len(LAT))])   # mm/day / 24
    assert any("/opendap/" in u and "precipitation[0:0]" in u for u in http.urls)
    assert not list((tmp_path / "w").glob("*"))              # nothing left behind


def _geotiff(path, a, west, north, step):
    """A float GeoTIFF with the grid tags CHC writes (Pillow, no GDAL)."""
    from PIL import Image, TiffImagePlugin
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33550] = (step, step, 0.0)
    ifd.tagtype[33550] = 12                                  # DOUBLE
    ifd[33922] = (0.0, 0.0, 0.0, west, north, 0.0)
    ifd.tagtype[33922] = 12
    Image.fromarray(a.astype(np.float32), mode="F").save(path, tiffinfo=ifd,
                                                          compression="tiff_lzw")


def test_chirts_day_reads_the_tif_and_masks_the_sea(tmp_path):
    lat = np.round(np.arange(-1.975, -1.70, 0.05), 3)
    lon = np.round(np.arange(30.025, 30.30, 0.05), 3)
    tpl = fetch.Template("temperature_2m", lat, lon, {}, {}, {}, {})
    a = np.full((60, 60), 25.0, np.float32)                  # 0.05 deg, top-left 0N 29E
    a[:, 0] = -9999.0                                        # sea, outside our cells
    tif = tmp_path / "day.tif"
    _geotiff(tif, a, 29.0, 0.0, 0.05)

    class Tif(FakeHTTP):
        def get(self, url, timeout=None):
            return Resp(content=tif.read_bytes())
    v = fetch.Fetcher(tmp_path / "w", Tif(tmp_path, [])).chirts_day(date(2025, 1, 1), tpl)
    assert v.shape == (len(lat), len(lon)) and np.all(v == 25.0)

    row = int(round((0.0 - lat[-1]) / 0.05 - 0.5))           # the cell of (lat[-1], lon[0])
    col = int(round((lon[0] - 29.0) / 0.05 - 0.5))
    a[row, col] = -9999.0
    _geotiff(tif, a, 29.0, 0.0, 0.05)
    v = fetch.Fetcher(tmp_path / "w", Tif(tmp_path, [])).chirts_day(date(2025, 1, 1), tpl)
    assert np.isnan(v[-1, 0]) and np.isfinite(v).sum() == v.size - 1


# ── the year's file ─────────────────────────────────────────────────────────────────────
def test_the_year_grows_append_only_and_stops_at_the_first_unpublished_day(tmp_path,
                                                                         template):
    pub = [date(2025, 1, d) for d in range(1, 5)]           # 1-4 Jan published
    http = FakeHTTP(tmp_path, pub[:2])
    f = fetch.Fetcher(tmp_path / "w", http)
    dst = tmp_path / "sim" / "2025.nc"
    r = fetch.update_truth_year("imerg", 2025, date(2025, 1, 4), dst, template, f)
    assert (r.new, r.ndays, r.last) == (2, 2, date(2025, 1, 2))
    assert r.stopped == "2025-01-03 not published yet"

    http.published = pub                                    # two more days appear
    r = fetch.update_truth_year("imerg", 2025, date(2025, 1, 3), dst, template, f)
    assert (r.new, r.ndays, r.last) == (1, 3, date(2025, 1, 3))   # not past ``upto``
    r = fetch.update_truth_year("imerg", 2025, date(2025, 1, 3), dst, template, f)
    assert r.new == 0

    with xr.open_dataset(dst) as ds:
        assert list(ds.data_vars) == ["precipitation"]
        assert ds["precipitation"].dims == ("time", "lat", "lon")
        assert ds["precipitation"].attrs["units"] == "mm/hr"
        assert ds["time"].encoding["units"].startswith("days since 2025-01-01")
        assert ds.attrs["title"] == "Tanzania IMERG daily rainfall 2025"
        assert "fetch.py" in ds.attrs["history"]
        np.testing.assert_allclose(ds["precipitation"].values[:, 0, 0], [1, 2, 3])


def test_an_outage_keeps_what_is_held_and_resumes(tmp_path, template, monkeypatch):
    pub = [date(2025, 1, d) for d in range(1, 4)]
    http = FakeHTTP(tmp_path, pub, fail=("20250102",))
    f = fetch.Fetcher(tmp_path / "w", http)
    dst = tmp_path / "2025.nc"
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)   # no back-off waits
    r = fetch.update_truth_year("imerg", 2025, date(2025, 1, 3), dst, template, f)
    assert (r.new, r.last) == (1, date(2025, 1, 1)) and "unreachable" in r.stopped
    http.fail = ()
    r = fetch.update_truth_year("imerg", 2025, date(2025, 1, 3), dst, template, f)
    assert (r.new, r.ndays) == (2, 3)


def test_a_link_to_the_archive_is_never_written_through(tmp_path, template):
    archive = tmp_path / "archive.nc"
    archive.write_bytes(b"archive")
    dst = tmp_path / "2025.nc"
    dst.symlink_to(archive)
    http = FakeHTTP(tmp_path, [date(2025, 1, 1)])
    fetch.update_truth_year("imerg", 2025, date(2025, 1, 1), dst, template,
                            fetch.Fetcher(tmp_path / "w", http))
    assert archive.read_bytes() == b"archive" and not dst.is_symlink()


# ── calendar and clock ──────────────────────────────────────────────────────────────────
def test_chirts_is_downloadable_month_by_month_but_scored_by_quarter():
    assert cal.downloadable("chirts", date(2025, 2, 5), 2025) is None
    assert cal.downloadable("chirts", date(2025, 2, 6), 2025) == date(2025, 1, 31)
    assert cal.downloadable("chirts", date(2025, 5, 6), 2025) == date(2025, 4, 30)
    assert cal.visible("chirts", date(2025, 5, 6), 2025).last == date(2025, 3, 31)
    assert cal.downloadable("imerg", date(2025, 1, 8), 2025) == date(2025, 1, 7)


def _script():
    spec = importlib.util.spec_from_file_location(
        "simulate_operational_fetch", REPO / "scripts" / "simulate_operational.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_clock_moves_a_week_per_step_and_stops_at_the_end():
    sim = _script()
    start, end = date(2025, 1, 1), date(2025, 1, 20)
    first = sim.next_clock(None, start, end, 7)
    assert first == date(2025, 1, 7)
    assert sim.next_clock(first, start, end, 7) == date(2025, 1, 14)
    assert sim.next_clock(date(2025, 1, 14), start, end, 7) == end


def test_the_dashboard_drops_its_caches_once_per_new_timeline(tmp_path):
    import os
    from ui.services import live
    tl = tmp_path / "timeline.csv"
    tl.write_text("a\n")
    assert live.refresh_if_new_scores(tl) is False          # first sight: remembered
    assert live.refresh_if_new_scores(tl) is False          # unchanged
    os.utime(tl, (tl.stat().st_atime, tl.stat().st_mtime + 10))
    assert live.refresh_if_new_scores(tl) is True           # a new row was logged
    assert live.refresh_if_new_scores(tmp_path / "none.csv") is False


def test_the_live_banner_reads_the_clock_and_the_last_step(tmp_path):
    import json
    from ui.services import live
    assert live.banner_text(tmp_path) is None               # not a live run
    (tmp_path / "clock.json").write_text(json.dumps(
        {"clock": "2025-03-11", "next_events": ["2025-03-17 imerg tick"]}))
    (tmp_path / "steps.csv").write_text(
        "clock,imerg_held_to,chirts_held_to\n2025-03-11,2025-03-10,2025-01-31\n")
    (tmp_path / "status.json").write_text(json.dumps({"last": "imerg tick: scored"}))
    text = live.banner_text(tmp_path)
    assert "simulated date: **2025-03-11**" in text and "IMERG to 2025-03-10" in text
    assert "CHIRTS to 2025-01-31" in text and "next: 2025-03-17 imerg tick" in text


def test_the_banner_says_where_a_running_step_is_going(tmp_path):
    import json
    from ui.services import live
    (tmp_path / "clock.json").write_text(json.dumps({"clock": None, "moving_to": "2025-01-07"}))
    assert "simulated date: **start → 2025-01-07**" in live.banner_text(tmp_path)
    (tmp_path / "clock.json").write_text(json.dumps({"clock": "2025-01-07", "moving_to": "2025-01-14"}))
    assert "simulated date: **2025-01-07 → 2025-01-14**" in live.banner_text(tmp_path)


def test_model_stages_run_side_by_side_when_asked(tmp_path, monkeypatch):
    """OPS_PARALLEL_MODELS=1: both stages start before either ends, each with its own log."""
    import time
    sim = _script()
    monkeypatch.delenv("OPS_RUN_PREFIX", raising=False)
    log = tmp_path / "step.log"
    cmds = {m: [sys.executable, "-c", "import time; time.sleep(1)"] for m in ("graphcast", "ifs")}
    monkeypatch.setenv("OPS_PARALLEL_MODELS", "1")
    t0 = time.time(); sim.run_models(cmds, None, log)
    assert time.time() - t0 < 1.8                                     # not 2 s in a row
    assert (tmp_path / "step.log.graphcast").exists() and (tmp_path / "step.log.ifs").exists()
    monkeypatch.setenv("OPS_PARALLEL_MODELS", "0")
    t0 = time.time(); sim.run_models(cmds, None, log)
    assert time.time() - t0 >= 2                                      # one after the other
    bad = {"graphcast": cmds["graphcast"], "ifs": [sys.executable, "-c", "raise SystemExit(3)"]}
    monkeypatch.setenv("OPS_PARALLEL_MODELS", "1")
    with pytest.raises(SystemExit, match="ifs"):
        sim.run_models(bad, None, log)


def test_the_banner_says_which_event_is_running_and_how_far(tmp_path):
    import json
    from ui.services import live
    (tmp_path / "clock.json").write_text(json.dumps(
        {"clock": None, "moving_to": "2025-01-07", "started_utc": "2020-01-01T00:00:00+00:00"}))
    assert "now:" not in live.banner_text(tmp_path)          # downloading only: no event log
    logs = tmp_path / "logs"; logs.mkdir()
    (logs / "2025-01-06_chirts_backfill.log").write_text("$ srun python -m verification.run "
                                                        "--lead-day 1 --year 2024 --product chirts\n")
    assert ("now: **scoring temperature (CHIRTS Tmax): all of 2024 (go-live backfill)**"
            in live.banner_text(tmp_path))
    (logs / "2025-01-06_chirts_backfill.log.graphcast").write_text(
        "IDR grid cells:   9%|▉ | 6001/68112\rIDR grid cells:  10%|▉ | 6561/68112")
    (logs / "2025-01-06_chirts_backfill.log.ifs").write_text("IDR grid cells:  26%|██▌ | 17649/68112")
    text = live.banner_text(tmp_path)
    assert "calibrating graphcast 10 %, ifs 26 %" in text


def test_the_banner_says_downloading_or_scoring_as_the_runner_reports(tmp_path):
    import json
    from ui.services import live
    (tmp_path / "status.json").write_text(json.dumps({"last": "imerg tick: scored"}))
    clock = {"clock": "2025-02-04", "moving_to": "2025-02-11",
             "started_utc": "2020-01-01T00:00:00+00:00",
             "now": "downloading temperature (CHIRTS Tmax): days 2025-01-01 to 2025-01-31"}
    (tmp_path / "clock.json").write_text(json.dumps(clock))
    text = live.banner_text(tmp_path)
    assert "now: **downloading temperature (CHIRTS Tmax): days 2025-01-01 to 2025-01-31**" in text
    assert "last done: rain (IMERG) tick: scored" in text
    clock["now"] = "scoring rain (IMERG): 2025 up to 2025-02-09"
    (tmp_path / "clock.json").write_text(json.dumps(clock))
    logs = tmp_path / "logs"; logs.mkdir()
    (logs / "2025-02-10_imerg_tick.log").write_text("$ verification.run\n")
    (logs / "2025-02-10_imerg_tick.log.ifs").write_text("IDR grid cells:  40%|█ | 1/2")
    assert ("now: **scoring rain (IMERG): 2025 up to 2025-02-09**, calibrating ifs 40 %"
            in live.banner_text(tmp_path))


def test_the_runner_says_what_it_does_in_the_clock(tmp_path, monkeypatch):
    import json
    sim = _script()
    path = tmp_path / "clock.json"
    sim.write_clock(path, {"clock": None, "moving_to": "2025-01-07"})
    monkeypatch.setattr(sim, "_NOW", path)
    sim.say("downloading rain (IMERG): days 2025-01-01 to 2025-01-06")
    c = json.loads(path.read_text())
    assert c["now"].startswith("downloading rain") and c["moving_to"] == "2025-01-07"


def test_rows_land_under_their_own_column_names(tmp_path):
    """A row with new columns rewrites the file once; a short row leaves blanks."""
    import csv
    from verification.ops.state import append_row
    f = tmp_path / "timeline.csv"
    append_row(f, {"sim_date": "2025-01-01", "crps_ifs": 2.05})
    append_row(f, {"sim_date": "2025-01-06", "fetched_days": 5, "crps_ifs": 2.75})
    append_row(f, {"crps_ifs": 2.24, "sim_date": "2025-01-20"})
    with f.open() as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["sim_date", "crps_ifs", "fetched_days"]
    assert [r["crps_ifs"] for r in rows] == ["2.05", "2.75", "2.24"]
    assert [r["fetched_days"] for r in rows] == ["", "5", ""]


def test_the_12_month_chart_runs_oldest_to_newest_with_the_year():
    from verification.rolling import Span
    from ui.components.monthly_chart import year_segments
    span = Span(2025, 1, True)                       # scored to January 2025
    assert span.chronological()[0] == (2024, 2) and span.chronological()[-1] == (2025, 1)
    labels = span.month_labels()
    assert labels[0] == "Feb 24" and labels[-1] == "Jan 25" and len(labels) == 12
    assert year_segments(labels) == [("2024", 0, 10), ("2025", 11, 11)]
    assert year_segments(["Jan", "Feb"]) == []       # a calendar year: no bands
    assert Span(2025, 3, False).month_labels() == ["Jan 25", "Feb 25", "Mar 25"]


def test_a_host_that_refuses_connections_fails_fast(monkeypatch):
    """A blocked host is tried twice with a short connect timeout, then Unreachable:
    the step goes on and the next one catches up (it used to take 19 minutes)."""
    import requests
    calls = []

    class Dead:
        def get(self, url, timeout=None, **kw):
            calls.append(timeout)
            raise requests.ConnectTimeout("no route")

    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    with pytest.raises(fetch.Unreachable):
        fetch._get(Dead(), "https://example.invalid/x")
    assert len(calls) == 2 and calls[0][0] <= 15


def test_lead_days_split_into_parallel_groups(monkeypatch):
    sim = _script()
    days = list(range(1, 10))
    monkeypatch.delenv("OPS_LEAD_GROUPS", raising=False)
    assert sim.lead_groups(days) == [[str(d) for d in days]]          # default: one job
    monkeypatch.setenv("OPS_LEAD_GROUPS", "3")
    g = sim.lead_groups(days)
    assert g == [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"]]
    assert [sim._group_key("ifs", x, 3) for x in g] == ["ifs_d1-3", "ifs_d4-6", "ifs_d7-9"]
    assert sim._group_key("ifs", g[0], 1) == "ifs"
    monkeypatch.setenv("OPS_LEAD_GROUPS", "4")                       # 9 days: 3+3+3
    assert sum(len(x) for x in sim.lead_groups(days)) == 9
    assert sim.lead_groups([1]) == [["1"]]                            # never more than days


def test_the_download_check_reads_the_netrc_without_showing_the_password(tmp_path, monkeypatch, capsys):
    from verification.ops import check
    f = tmp_path / "netrc"
    monkeypatch.setenv("NETRC", str(f))
    assert not check.check_netrc()                                     # missing
    f.write_text("machine example.org login a password b\n"); f.chmod(0o600)
    assert not check.check_netrc()                                     # no Earthdata line
    f.write_text("machine urs.earthdata.nasa.gov login agency password s3cret\n")
    f.chmod(0o644)
    assert not check.check_netrc()                                     # readable by others
    f.chmod(0o600)
    assert check.check_netrc()
    assert "s3cret" not in capsys.readouterr().out


def test_the_download_check_picks_days_already_published():
    from verification.ops import check
    d = check.default_days(date(2026, 12, 9))
    assert d["imerg"] == date(2026, 12, 6) and d["chirts"] == date(2026, 11, 1)
    assert check.default_days(date(2026, 12, 4))["chirts"] == date(2026, 10, 1)


# ── the Harmonizer's drop, collected into the yearly files (2026 replay) ─────────────
from verification.ops import collect as fc_collect


def _dated(drop, model, d, h, value, var="precipitation", path="raw/imerg/precipitation",
           mark=True):
    ds = xr.Dataset(
        {var: (("prediction_timedelta", "time", "lat", "lon"),
               np.full((1, 1, LAT.size, LON.size), value, "float32"), {"units": "mm/hr"})},
        coords={"prediction_timedelta": [np.timedelta64(h, "h")],
                "time": [np.datetime64(d, "ns")], "lat": LAT, "lon": LON},
        attrs={"model": model, "lead_hours": h, "init_time": str(d), "history": "harmonised"})
    p = drop / "TMA-local-engine" / path / str(d.year) / model / f"{d:%Y%m%d}_{h}h.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(p)
    if mark:
        (drop / ".published" / model).mkdir(parents=True, exist_ok=True)
        (drop / ".published" / model / d.isoformat()).touch()


def test_collect_takes_finished_runs_up_to_the_clock_once(tmp_path):
    drop, dest = tmp_path / "drop", tmp_path / "data"
    for i, d in enumerate([date(2026, 1, 3), date(2026, 1, 1), date(2026, 1, 2)]):
        _dated(drop, "ifs", d, 24, float(i))
    _dated(drop, "ifs", date(2026, 1, 9), 24, 9.0)                  # after the clock
    _dated(drop, "ifs", date(2026, 1, 4), 24, 4.0, mark=False)      # still being written
    r = fc_collect.collect(drop, dest, ["ifs"], [1], date(2026, 1, 7),
                           variables=("precipitation",))
    assert r.runs == {"ifs": 3} and r.held_to == {"ifs": "2026-01-03"}
    f = dest / "forecast/gridded/precipitation/2026/ifs/24h.nc"
    with xr.open_dataset(f) as ds:
        assert [str(t)[:10] for t in ds.time.values] == ["2026-01-01", "2026-01-02",
                                                         "2026-01-03"]
        assert ds.precipitation.isel(time=0).mean().item() == 1.0    # sorted by date
        assert ds.attrs["days_published"] == 3 and "init_time" not in ds.attrs
    again = fc_collect.collect(drop, dest, ["ifs"], [1], date(2026, 1, 7),
                               variables=("precipitation",))
    assert again.total == 0 and again.files == 0
    (drop / ".published/ifs/2026-01-04").touch()                      # now finished
    r = fc_collect.collect(drop, dest, ["ifs"], [1], date(2026, 1, 14),
                           variables=("precipitation",))
    assert r.runs == {"ifs": 2}
    with xr.open_dataset(f) as ds:
        assert ds.sizes["time"] == 5


def test_collect_maps_temperature_and_skips_missing_leads(tmp_path):
    drop, dest = tmp_path / "drop", tmp_path / "data"
    _dated(drop, "aifs_ens", date(2026, 1, 1), 48, 30.0, var="temperature_2m",
           path="raw/gridded/temperature_2m_max")
    r = fc_collect.collect(drop, dest, ["aifs_ens"], [1, 2], date(2026, 1, 1),
                           variables=("temperature_max",))
    assert r.files == 1
    assert (dest / "forecast/gridded/temperature_max/2026/aifs_ens/48h.nc").exists()
    assert not (dest / "forecast/gridded/temperature_max/2026/aifs_ens/24h.nc").exists()


def test_scorable_leads_wait_until_a_forecast_day_is_inside_the_truth(tmp_path):
    """First rain tick of the 2026 replay: runs from 1 Jan, IMERG to 4 Jan. Lead 3 (1 Jan
    + 3 = 4 Jan) can be scored, leads 4-9 wait; a model without 2026 runs does not count."""
    sim = _script()
    box = sim.Sandbox(tmp_path / "sim", tmp_path / "data")
    drop = tmp_path / "drop"
    for d in (date(2026, 1, 1), date(2026, 1, 2)):
        _dated(drop, "ifs", d, 24, 1.0)
    _dated(drop, "aifs_ens", date(2026, 1, 2), 24, 1.0)
    fc_collect.collect(drop, tmp_path / "data" / "tanzania", ["ifs", "aifs_ens"], [1],
                       date(2026, 1, 7), variables=("precipitation",))
    leads = list(range(1, 10))
    # The latest first run decides (aifs_ens from 2 Jan): 2 Jan + 2 = 4 Jan.
    assert sim.scorable_leads(box, "precipitation", ["ifs", "aifs_ens", "graphcast"],
                              leads, 2026, date(2026, 1, 4)) == [1, 2]
    assert sim.scorable_leads(box, "precipitation", ["ifs"], leads, 2026,
                              date(2026, 1, 4)) == [1, 2, 3]
    assert sim.scorable_leads(box, "precipitation", ["ifs"], leads, 2026,
                              date(2026, 1, 18)) == leads
    assert sim.scorable_leads(box, "precipitation", ["graphcast"], leads, 2026,
                              date(2026, 1, 4)) == leads          # nothing to judge by


def test_live_reruns_today_where_a_replay_finishes(tmp_path):
    """--live: a clock already on today runs today again (new forecast runs, new truth
    days, events now due) and is never 'finished'; a replay at its end stops."""
    import json
    from argparse import Namespace
    from types import SimpleNamespace as NS
    sim = _script()
    today = date(2026, 12, 10)
    written = []

    def ctx():
        return NS(box=NS(ops=tmp_path), models=[], leads=[1],
                  truths=NS(bring=lambda *a: None, got={"days": 0, "mb": 0.0}, notes=[]),
                  state=NS(write_status=lambda d, note: written.append(d)))

    sim.write_clock(tmp_path / "clock.json", {"clock": today.isoformat()})
    replay = Namespace(live=False, start=date(2026, 1, 1), end=today, step_days=7,
                       forecast_drop=None)
    assert sim.step(replay, [], ctx(), []) == 0 and written == []      # finished: no step

    live = Namespace(**{**vars(replay), "live": True})
    assert sim.step(live, [], ctx(), []) == 0
    clock = json.loads((tmp_path / "clock.json").read_text())
    assert written == [today] and clock["clock"] == today.isoformat()
    assert clock["live"] is True and clock["finished"] is False

    # behind: a live clock catches up a week at a time, never past today
    assert sim.next_clock(date(2026, 11, 30), live.start, today, 7) == date(2026, 12, 7)
    assert sim.next_clock(date(2026, 12, 7), live.start, today, 7) == today

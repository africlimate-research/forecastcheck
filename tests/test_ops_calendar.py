"""The operational calendar: release dates, ticks, the expanding window, truncation."""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from verification.ops import calendar as cal
from verification.ops.state import State
from verification.ops.truth import last_valid_day, truncate


# ── release dates ───────────────────────────────────────────────────────────────────────
def test_chirps_final_uses_measured_dates_then_the_15th():
    assert cal.chirps_final_available(2025, 12) == date(2026, 1, 15)
    assert cal.chirps_final_available(2026, 10) == date(2026, 11, 13)
    assert cal.chirps_final_available(2025, 3) == date(2025, 4, 15)


@pytest.mark.parametrize("day,end", [
    (date(2025, 1, 1), date(2025, 1, 5)), (date(2025, 1, 5), date(2025, 1, 5)),
    (date(2025, 1, 6), date(2025, 1, 10)), (date(2025, 2, 27), date(2025, 2, 28)),
    (date(2024, 2, 26), date(2024, 2, 29)), (date(2025, 12, 31), date(2025, 12, 31)),
])
def test_pentads_end_on_the_5th_10th_and_month_end(day, end):
    assert cal.pentad_end(day) == end


def test_chirps_prelim_two_days_after_its_pentad():
    # 26-30 Nov came on 2 Dec (measured)
    assert cal.chirps_prelim_available(date(2026, 11, 28)) == date(2026, 12, 2)


def test_chirts_quarter_on_the_6th_after_it():
    assert [cal.chirts_quarter_available(2025, q) for q in (1, 2, 3, 4)] == [
        date(2025, 4, 6), date(2025, 7, 6), date(2025, 10, 6), date(2026, 1, 6)]


# ── visible days ────────────────────────────────────────────────────────────────────────
def test_imerg_late_shows_up_to_yesterday():
    assert cal.visible("imerg", date(2025, 3, 10), 2025).last == date(2025, 3, 9)
    assert cal.visible("imerg", date(2025, 1, 1), 2025).last is None
    assert cal.visible("imerg", date(2026, 1, 5), 2025).last == date(2025, 12, 31)


def test_chirps_final_months_then_preliminary_pentads():
    v = cal.visible("chirps", date(2025, 3, 20), 2025)
    assert v.final_to == date(2025, 2, 28)          # February's final came on 15 Mar
    assert v.prelim_to == date(2025, 3, 15)         # pentad 11-15 Mar out on 17 Mar
    assert v.last == date(2025, 3, 15)


def test_chirts_whole_quarters_only():
    assert cal.visible("chirts", date(2025, 4, 5), 2025).last is None
    assert cal.visible("chirts", date(2025, 4, 6), 2025).last == date(2025, 3, 31)
    assert cal.visible("chirts", date(2026, 1, 6), 2025).last == date(2025, 12, 31)


# ── ticks ───────────────────────────────────────────────────────────────────────────────
def test_2025_has_26_rain_ticks_on_mondays_two_weeks_apart():
    ticks = cal.rain_ticks(date(2025, 1, 1), date(2025, 12, 31))
    assert len(ticks) == 26
    assert ticks[0] == date(2025, 1, 6) and ticks[-1] == date(2025, 12, 22)
    assert all(t.weekday() == 0 for t in ticks)
    assert {(b - a).days for a, b in zip(ticks, ticks[1:])} == {14}


def test_2025_test_year_has_4_temperature_ticks():
    ticks = cal.temperature_ticks(date(2025, 1, 1), date(2026, 1, 20))
    # 6 Jan 2025 is 2024's last quarter: it brings no 2025 day.
    assert ticks[0] == date(2025, 1, 6)
    assert cal.visible("chirts", ticks[0], 2025).last is None
    assert ticks[1:] == [date(2025, 4, 6), date(2025, 7, 6), date(2025, 10, 6),
                         date(2026, 1, 6)]


# ── windows ─────────────────────────────────────────────────────────────────────────────
def test_window_stays_on_2025_until_its_december_is_published():
    w = cal.window(date(2026, 1, 14), "chirps")
    assert (w.train[0], w.train[-1], w.test) == (2016, 2024, 2025)
    w = cal.window(date(2026, 1, 15), "chirps")
    assert (w.train[0], w.train[-1], w.test) == (2016, 2025, 2026)
    assert w.label == "train2016-2025"


def test_each_truth_retrains_on_its_own_date():
    assert cal.window(date(2026, 1, 1), "imerg").test == 2026          # Late: 1 Jan
    assert cal.window(date(2026, 1, 5), "chirts").test == 2025
    assert cal.window(date(2026, 1, 6), "chirts").test == 2026
    assert cal.retrain_due(date(2026, 1, 6), "chirts", 2024)
    assert not cal.retrain_due(date(2026, 1, 5), "chirts", 2024)


def test_a_january_retrain_closes_the_previous_year():
    for truth in ("imerg", "chirps", "chirts"):
        day = cal.december_published(truth, 2025)
        w = cal.retrain_window(day)
        assert (w.train[0], w.train[-1], w.test) == (2016, 2024, 2025)
        # and the window the runner moves to that day is one year on
        assert cal.window(day, truth).train[-1] == 2025


def test_fgn_has_three_training_years_for_2025_and_is_calibrated():
    fgn_years = [2022, 2023, 2024, 2025]
    assert cal.calibrated(fgn_years, cal.window(date(2025, 6, 1), "chirts").train)
    assert not cal.calibrated([2023, 2024], tuple(range(2016, 2025)))


# ── truncation and state ────────────────────────────────────────────────────────────────
def _year(stop_valid: str):
    t = pd.date_range("2025-01-01", "2025-12-31")
    v = np.ones((len(t), 2, 2), "float32")
    v[t > pd.Timestamp(stop_valid)] = np.nan
    return xr.Dataset({"precipitation": (("time", "lat", "lon"), v)},
                      coords={"time": t, "lat": [0.0, 0.1], "lon": [30.0, 30.1]})


def test_truncated_truth_holds_exactly_the_visible_days():
    ds = _year("2025-09-30")
    assert last_valid_day(ds, "precipitation") == date(2025, 9, 30)
    last = cal.visible("imerg", date(2025, 3, 10), 2025).last
    cut = truncate(ds, last)
    assert pd.Timestamp(cut.time.values[-1]).date() == date(2025, 3, 9)
    assert cut.sizes["time"] == 68
    assert truncate(ds, None).sizes["time"] == 0


def test_state_round_trips_and_knows_what_is_done(tmp_path):
    s = State(tmp_path)
    s.stamp("imerg").last_event = "2025-03-10"
    s.stamp("imerg").train_end = 2024
    s.save()
    s2 = State(tmp_path)
    assert s2.done("imerg", date(2025, 3, 10))
    assert not s2.done("imerg", date(2025, 3, 24))
    assert not s2.done("chirts", date(2025, 4, 6))
    assert s2.stamp("imerg").train_end == 2024


# ── the go-live backfill ───────────────────────────────────────────────────────────────
def test_backfill_scores_the_year_before_on_the_years_before_it():
    w = cal.backfill_window(2026)
    assert w.test == 2025 and w.train == tuple(range(2016, 2025))
    assert w.label == "train2016-2024"


def test_backfill_waits_for_the_backfilled_december():
    go_live = date(2025, 1, 1)
    assert cal.backfill_day("imerg", 2025, go_live) == date(2025, 1, 1)
    assert cal.backfill_day("chirts", 2025, go_live) == date(2025, 1, 6)   # Q4 2024


def test_the_replay_backfills_before_its_first_tick():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "simulate_operational",
        Path(__file__).resolve().parent.parent / "scripts" / "simulate_operational.py")
    sim = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sim                 # its dataclasses look themselves up
    spec.loader.exec_module(sim)
    evs = sim.events(date(2025, 1, 1), date(2025, 1, 10), ["imerg", "chirts"])
    assert [(e.day.isoformat(), e.truth, e.kind) for e in evs] == [
        ("2025-01-01", "imerg", "backfill"),
        ("2025-01-06", "chirts", "backfill"),
        ("2025-01-06", "chirts", "tick"),
        ("2025-01-06", "imerg", "tick"),
    ]
    assert all(e.kind != "backfill" for e in
               sim.events(date(2025, 1, 1), date(2025, 1, 10), ["imerg"], backfill=False))

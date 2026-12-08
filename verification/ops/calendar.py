"""When each truth is published, when the runner scores, and which years it trains on.

Pure functions on dates, no I/O: the operational runner and the 2025 replay
(``scripts/simulate_operational.py``) both ask this module the same questions.

Release dates were read on the providers' servers on 7 Dec 2026 (see
OPERATIONAL_PLAN.md, "When CHIRPS, IMERG and CHIRTS come out"):

- IMERG Late: every day, about 14.5 h after the day ends, so day D is usable on D+1;
- CHIRPS final: the 10th-16th of the next month (measured dates below, else the 15th);
- CHIRPS preliminary: about 2 days after its pentad ends;
- CHIRTS-ERA5: monthly on the 5th-8th; the runner scores temperature once a quarter,
  on the 6th of the month after the quarter.

Cadence (decided): rain every other Monday, temperature every quarter, and the yearly
retrain of each truth once that truth's December is published.
"""
from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass
from datetime import date, timedelta

TRAIN_START = 2016          # training = TRAIN_START … Y-1 (expanding window)
MIN_TRAIN_YEARS = 3         # fewer: the model is scored raw only

#: Rain truths and temperature truths this module knows the release rules of.
RAIN_TRUTHS = ("imerg", "chirps")
TEMPERATURE_TRUTHS = ("chirts",)

#: CHIRPS final release dates measured on CHC's server: (year, month) → date.
CHIRPS_FINAL_MEASURED = {
    (2025, 12): date(2026, 1, 15),
    (2026, 9): date(2026, 10, 15),
    (2026, 10): date(2026, 11, 13),
}
CHIRPS_FINAL_DEFAULT_DAY = 15
CHIRPS_PRELIM_LAG_DAYS = 2
CHIRTS_QUARTER_DAY = 6
IMERG_LATE_LAG_DAYS = 1


def _next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def _month_end(year: int, month: int) -> date:
    return date(year, month, _cal.monthrange(year, month)[1])


# ── release dates ───────────────────────────────────────────────────────────────────────
def imerg_late_available(day: date) -> date:
    """The date IMERG Late for ``day`` can be used: the next day (it lands ~14:30 UTC)."""
    return day + timedelta(days=IMERG_LATE_LAG_DAYS)


def chirps_final_available(year: int, month: int) -> date:
    """The date the final CHIRPS of a month is published."""
    if (year, month) in CHIRPS_FINAL_MEASURED:
        return CHIRPS_FINAL_MEASURED[(year, month)]
    ny, nm = _next_month(year, month)
    return date(ny, nm, CHIRPS_FINAL_DEFAULT_DAY)


def pentad_end(day: date) -> date:
    """Last day of the CHIRPS pentad holding ``day``: the 5th, 10th … 25th, month end."""
    if day.day > 25:
        return _month_end(day.year, day.month)
    return date(day.year, day.month, ((day.day - 1) // 5 + 1) * 5)


def chirps_prelim_available(day: date) -> date:
    """The date the preliminary CHIRPS for ``day`` is published."""
    return pentad_end(day) + timedelta(days=CHIRPS_PRELIM_LAG_DAYS)


def quarter_of(day: date) -> int:
    return (day.month - 1) // 3 + 1


def chirts_month_available(year: int, month: int) -> date:
    """The date a CHIRTS-ERA5 month can be downloaded: the 6th of the next month (CHC
    posts a month's daily files together; January 2025's are dated 6 Feb 2025)."""
    ny, nm = _next_month(year, month)
    return date(ny, nm, CHIRTS_QUARTER_DAY)


def chirts_quarter_available(year: int, quarter: int) -> date:
    """The date the runner treats a CHIRTS quarter as complete: the 6th after it."""
    return chirts_month_available(year, quarter * 3)


def downloadable(truth: str, today: date, year: int) -> date | None:
    """The last day of ``year`` the online runner may download by ``today``. Rain: the
    same as :func:`visible`. CHIRTS: month by month as CHC posts it, so the file grows
    between the quarterly scorings (the scoring itself still waits for the quarter)."""
    if truth == "chirts":
        last = None
        for m in range(1, 13):
            if chirts_month_available(year, m) <= today:
                last = _month_end(year, m)
        return _clip(last, year)
    return visible(truth, today, year).last


# ── what is visible on a date ───────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Visible:
    """Truth days of one year visible on a date: final up to ``final_to``, then
    preliminary up to ``prelim_to`` (None: none of that kind)."""
    final_to: date | None
    prelim_to: date | None = None

    @property
    def last(self) -> date | None:
        return self.prelim_to or self.final_to


def _clip(d: date | None, year: int) -> date | None:
    if d is None or d < date(year, 1, 1):
        return None
    return min(d, date(year, 12, 31))


def visible(truth: str, today: date, year: int) -> Visible:
    """Which days of ``year`` the truth has published by ``today`` (calendar only: a
    product that stopped, like IMERG Final in Sep 2025, is clipped by its file)."""
    if truth == "imerg":
        return Visible(_clip(today - timedelta(days=IMERG_LATE_LAG_DAYS), year))
    if truth == "chirps":
        final = None
        for m in range(1, 13):
            if chirps_final_available(year, m) <= today:
                final = _month_end(year, m)
        prelim = None
        d = (final + timedelta(days=1)) if final else date(year, 1, 1)
        while d.year == year and chirps_prelim_available(d) <= today:
            prelim = pentad_end(d)
            d = prelim + timedelta(days=1)
        return Visible(_clip(final, year), _clip(prelim, year))
    if truth == "chirts":
        last = None
        for q in range(1, 5):
            if chirts_quarter_available(year, q) <= today:
                last = _month_end(year, q * 3)
        return Visible(_clip(last, year))
    raise ValueError(f"no release rule for truth {truth!r}")


def december_published(truth: str, year: int) -> date:
    """The date ``year``'s December of a truth is published: the retrain is due then."""
    if truth == "imerg":
        return imerg_late_available(date(year, 12, 31))
    if truth == "chirps":
        return chirps_final_available(year, 12)
    if truth == "chirts":
        return chirts_quarter_available(year, 4)
    raise ValueError(f"no release rule for truth {truth!r}")


# ── ticks ───────────────────────────────────────────────────────────────────────────────
def rain_ticks(start: date, end: date) -> list[date]:
    """Every other Monday from the first Monday of ``start``'s year, within [start, end]."""
    jan1 = date(start.year, 1, 1)
    d = jan1 + timedelta(days=(7 - jan1.weekday()) % 7)
    out = []
    while d <= end:
        if d >= start:
            out.append(d)
        d += timedelta(days=14)
    return out


def temperature_ticks(start: date, end: date) -> list[date]:
    """The dates a CHIRTS quarter lands, within [start, end]."""
    out = []
    for y in range(start.year - 1, end.year + 1):
        for q in range(1, 5):
            d = chirts_quarter_available(y, q)
            if start <= d <= end:
                out.append(d)
    return sorted(out)


# ── windows ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Window:
    train: tuple[int, ...]
    test: int

    @property
    def label(self) -> str:
        return f"train{self.train[0]}-{self.train[-1]}"


def window(today: date, truth: str, train_start: int = TRAIN_START) -> Window:
    """Training 2016 … Y-1 and test Y, once the truth's December of Y-1 is published;
    before that, still 2016 … Y-2 and test Y-1."""
    y = today.year
    if today < december_published(truth, y - 1):
        y -= 1
    return Window(tuple(range(train_start, y)), y)


def retrain_window(today: date, train_start: int = TRAIN_START) -> Window:
    """The window a January retrain closes: training … Y-2 and test Y-1, Y = today.year.
    Taken from the date, never from a stored stamp, so a wrong stamp cannot move it."""
    y = today.year - 1
    return Window(tuple(range(train_start, y)), y)


def backfill_window(test_year: int, train_start: int = TRAIN_START) -> Window:
    """The one-off go-live backfill: the year before the first test year, scored with a
    fit on the years before it (… Y-2), so the dashboard has 12 months from day one."""
    y = test_year - 1
    return Window(tuple(range(train_start, y)), y)


def backfill_day(truth: str, test_year: int, go_live: date) -> date:
    """When the backfill can run: once the backfilled year's December is published."""
    return max(go_live, december_published(truth, test_year - 1))


def retrain_due(today: date, truth: str, last_train_end: int | None) -> bool:
    """True when the window has moved past the last fit's final training year."""
    return last_train_end is not None and window(today, truth).train[-1] > last_train_end


def calibrated(years_on_disk, train: tuple[int, ...],
               min_years: int = MIN_TRAIN_YEARS) -> bool:
    """A model is calibrated when it has at least ``min_years`` of the training years."""
    return len(set(years_on_disk) & set(train)) >= min_years

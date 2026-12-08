#!/usr/bin/env python
"""Replay a past year as if it were the current one: the operational plan, on this machine.

The clock walks from --start to --end. Each event sees only the truth its provider had
published by that date (verification.ops.calendar), and runs what the agency's runner
would run:

- a rain tick (every other Monday) and a temperature tick (when a CHIRTS quarter lands):
  write the test year's truth cut to the visible days, calibrate each model on the
  window's training years (fewer than 3: scored raw), score raw and calibrated, delete
  the calibrated forecasts (``idr/``), and log a timeline row;
- the yearly retrain of a truth, once its December is published: rescore the finished
  year with its full truth, freeze its scores under its window, then fit on one more
  year. Saving that fit is change M, not written yet: the fit is timed, then discarded;
- the go-live backfill, once per truth (--backfill, on by default): the year before the
  first test year, scored with a fit on the years before it and frozen, so the
  dashboard's last 12 months are full from day one. It runs once that year's December
  is published.

Everything is written under a sandbox data root (default ``data_sim/``): its
``forecast/`` and ``assets/`` are symlinks to the real data, the truths of past years
too; only the test year's truth is a real (cut) file. The real ``data/`` is only read.

Usage:
  python scripts/simulate_operational.py --dry               # list the events, run nothing
  python scripts/simulate_operational.py --end 2025-01-20    # one tick
  python scripts/simulate_operational.py                     # the whole replay
  VERIFICATION_DATA_ROOT=data_sim streamlit run ui/app.py    # watch it in the dashboard
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from verification.ops import calendar as cal          # noqa: E402
from verification.ops.state import State, append_row  # noqa: E402
from verification.ops.truth import last_valid_day, truncate  # noqa: E402

COUNTRY = "tanzania"
#: truth → variable it scores, and the raw metrics the pipeline computes for it
TRUTHS = {"imerg": "precipitation", "chirts": "temperature_max"}
RAW_METRICS = ["mae", "bias", "pearsonr", "spearmanr"]
IDR_METRICS = ["crps", "roc", "reliability", "cost_loss"]


@dataclass(frozen=True)
class Event:
    day: date
    truth: str
    kind: str            # "backfill", "tick" or "retrain"

    @property
    def variable(self) -> str:
        return TRUTHS[self.truth]


KIND_ORDER = {"backfill": 0, "retrain": 1, "tick": 2}


def events(start: date, end: date, truths, backfill: bool = True) -> list[Event]:
    out = []
    for truth in truths:
        if backfill:
            day = cal.backfill_day(truth, start.year, start)
            if day <= end:
                out.append(Event(day, truth, "backfill"))
        ticks = (cal.rain_ticks(start, end) if truth in cal.RAIN_TRUTHS
                 else cal.temperature_ticks(start, end))
        # The replay starts with the fit on 2016 … start.year-1 in place, so only the
        # Decembers from the start year on bring a retrain.
        retrains = {cal.december_published(truth, y) for y in range(start.year, end.year + 1)}
        retrains = {d for d in retrains if start <= d <= end}
        out += [Event(d, truth, "tick") for d in ticks if d not in retrains]
        out += [Event(d, truth, "retrain") for d in retrains]
    return sorted(out, key=lambda e: (e.day, KIND_ORDER[e.kind], e.truth))


# ── sandbox ─────────────────────────────────────────────────────────────────────────────
class Sandbox:
    def __init__(self, root: Path, source: Path):
        self.root = root                       # the VERIFICATION_DATA_ROOT
        self.home = root / COUNTRY
        self.src = source / COUNTRY
        self.ops = self.home / "ops"

    def build(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        for name in ("forecast", "assets"):
            link = self.home / name
            if not link.exists():
                link.symlink_to(self.src / name)

    def truth_src(self, truth, year) -> Path:
        return self.src / "truth" / truth / "gridded" / TRUTHS[truth] / f"{year}.nc"

    def truth_dst(self, truth, year) -> Path:
        return self.home / "truth" / truth / "gridded" / TRUTHS[truth] / f"{year}.nc"

    def link_full_truth(self, truth, year) -> None:
        """A finished year's truth: a link to the real file, replacing any cut copy."""
        dst = self.truth_dst(truth, year)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(self.truth_src(truth, year))

    def link_truth(self, truth, years) -> None:
        for y in years:
            src, dst = self.truth_src(truth, y), self.truth_dst(truth, y)
            if not src.exists():
                continue
            if dst.is_symlink() or not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink():
                    dst.unlink()
                dst.symlink_to(src)

    def write_cut_truth(self, truth, year, last) -> tuple[date | None, int]:
        """The year's truth cut to ``last`` (and to the product's own end), written as a
        real file. Returns (last day written, number of days)."""
        src, dst = self.truth_src(truth, year), self.truth_dst(truth, year)
        with xr.open_dataset(src) as ds:
            var = TRUTHS[truth] if TRUTHS[truth] in ds else list(ds.data_vars)[0]
            end = last_valid_day(ds, var)
            upto = min(last, end) if (last and end) else None
            cut = truncate(ds, upto).load()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if upto is None:                  # nothing published yet: no file at all
            return None, 0
        tmp = dst.with_name(dst.name + ".tmp")
        cut.to_netcdf(tmp)
        os.replace(tmp, dst)
        return upto, int(cut.sizes["time"])

    def forecast_years(self, variable, model) -> list[int]:
        base = self.src / "forecast" / "gridded" / variable
        return sorted(int(p.parent.name) for p in base.glob(f"*/{model}") if p.is_dir())

    def idr_dir(self, truth) -> Path:
        return self.home / "idr" / truth

    def diag(self, model, variable, truth, metric, year, lead_h) -> Path:
        return (self.home / "diagnostics" / model / variable / truth / "gridded" / metric
                / str(year) / "annual_monthly_averages" / f"{lead_h}h.nc")

    def disk_gb(self) -> float:
        total = 0
        for dirpath, _dirs, files in os.walk(self.home, followlinks=False):
            for f in files:
                p = Path(dirpath) / f
                if not p.is_symlink():
                    total += p.stat().st_size
        return total / 1e9


# ── one stage ───────────────────────────────────────────────────────────────────────────
def run(cmd, env, log) -> float:
    t0 = time.time()
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n"); fh.flush()
        rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
    if rc != 0:
        raise SystemExit(f"stage failed ({rc}): {' '.join(cmd)} — see {log}")
    return time.time() - t0


def score(box, ev, win, models, leads, env, log, n_jobs) -> dict:
    """Calibrate and score one truth on one window; delete idr/. Returns timings, models."""
    py = sys.executable
    lead_days = [str(x) for x in leads]
    calibrated = [m for m in models
                  if cal.calibrated(box.forecast_years(ev.variable, m), win.train)]
    raw_only = [m for m in models if m not in calibrated]
    t = {"cal_s": 0.0, "score_s": 0.0}
    t["score_s"] += run([py, "-m", "verification.run", "--model", *models,
                         "--variable", ev.variable, "--metric", *RAW_METRICS,
                         "--lead-day", *lead_days, "--year", str(win.test),
                         "--product", ev.truth], env, log)
    for m in calibrated:
        cmd = [py, "-m", "calibration.run", "--variable", ev.variable, "--model", m,
               "--leads", ",".join(lead_days), "--train-years", ",".join(map(str, win.train)),
               "--test-year", str(win.test), "--product", ev.truth]
        if n_jobs:
            cmd += ["--n-jobs", str(n_jobs)]
        t["cal_s"] += run(cmd, env, log)
    if calibrated:
        t["score_s"] += run([py, "-m", "verification.run",
                             "--model", *[f"{m}-idr" for m in calibrated],
                             "--variable", ev.variable, "--metric", *IDR_METRICS,
                             "--lead-day", *lead_days, "--year", str(win.test),
                             "--product", ev.truth], env, log)
    t["idr_gb"] = sum(p.stat().st_size for p in box.idr_dir(ev.truth).rglob("*.nc")) / 1e9
    shutil.rmtree(box.idr_dir(ev.truth), ignore_errors=True)       # --no-keep-idr
    return {**t, "calibrated": calibrated, "raw": raw_only}


def headline(box, ev, models, lead, year) -> dict:
    """CRPS (calibrated) and bias (raw), country mean, in mm/day or degC."""
    scale = 24.0 if ev.variable == "precipitation" else 1.0
    out = {}
    for m in models:
        for key, model, metric in (("crps", f"{m}-idr", "crps"), ("bias", m, "bias")):
            p = box.diag(model, ev.variable, ev.truth, metric, year, lead * 24)
            v = np.nan
            if p.exists():
                with xr.open_dataset(p) as d:
                    v = float(np.nanmean(d["annual_average"].values)) * scale
            out[f"{key}_{m}"] = round(v, 3)
    return out


def freeze(box, ev, win) -> Path:
    """Copy the finished year's scores of this truth under its window label."""
    dst = box.home / "diagnostics_frozen" / win.label
    for model_dir in (box.home / "diagnostics").glob("*"):
        src = model_dir / ev.variable / ev.truth / "gridded"
        for year_dir in src.glob(f"*/{win.test}"):
            rel = year_dir.relative_to(box.home / "diagnostics")
            shutil.copytree(year_dir, dst / rel, dirs_exist_ok=True)
    return dst


def backfill(box, ev, win, models, leads, env, logs, n_jobs, state, timeline) -> None:
    """The go-live backfill of one truth: score the year before the first test year with
    its full truth and a fit on the years before it, then freeze it. Once per truth: it
    leaves the truth's stamp alone apart from the frozen label."""
    st = state.stamp(ev.truth)
    if win.label in st.frozen:
        print(f"{ev.day} {ev.truth} backfill: {win.test} frozen before, skipped")
        return
    if not box.truth_src(ev.truth, win.test).exists():
        raise SystemExit(f"{ev.truth}: no {win.test} truth to backfill with")
    t0 = time.time()
    log = logs / f"{ev.day}_{ev.truth}_backfill.log"
    box.link_truth(ev.truth, win.train)
    box.link_full_truth(ev.truth, win.test)
    with xr.open_dataset(box.truth_src(ev.truth, win.test)) as ds:
        var = TRUTHS[ev.truth] if TRUTHS[ev.truth] in ds else list(ds.data_vars)[0]
        last = last_valid_day(ds, var)
        ndays = int(ds.sizes["time"]) if last is None else int(
            (ds["time"].values.astype("datetime64[D]") <= np.datetime64(last)).sum())
    timings = score(box, ev, win, models, leads, env, log, n_jobs)
    frozen = freeze(box, ev, win)
    st.frozen.append(win.label)
    action = f"backfilled {win.test}; frozen under {frozen.relative_to(box.home)}"
    row = {
        "sim_date": ev.day.isoformat(), "event": ev.kind, "truth": ev.truth,
        "variable": ev.variable, "window": win.label, "test_year": win.test,
        "visible_to": last.isoformat() if last else "", "days_visible": ndays,
        "action": action,
        "calibrated": " ".join(timings["calibrated"]), "raw": " ".join(timings["raw"]),
        "calibrate_min": round(timings["cal_s"] / 60, 2),
        "score_min": round(timings["score_s"] / 60, 2), "refit_min": 0.0,
        "wall_min": round((time.time() - t0) / 60, 2),
        "idr_gb_peak": round(timings["idr_gb"], 2),
        "sandbox_gb": round(box.disk_gb(), 2),
        **headline(box, ev, models, leads[0], win.test),
    }
    append_row(timeline, row)
    state.save()
    state.write_status(ev.day, f"{ev.truth} backfill: {action}")
    print(f"{ev.day} {ev.truth:7s} backfill {win.label}/test {win.test} days={ndays:3d}  "
          f"{action}  ({row['wall_min']} min)", flush=True)


# ── the replay ──────────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", default="2025-01-01", type=date.fromisoformat)
    ap.add_argument("--end", default="2026-01-20", type=date.fromisoformat)
    ap.add_argument("--models", default="graphcast,ifs")
    ap.add_argument("--leads", default="1")
    ap.add_argument("--truths", default="imerg,chirts")
    ap.add_argument("--root", default=str(REPO / "data_sim"), help="sandbox data root")
    ap.add_argument("--source", default=str(REPO / "data"), help="real data root (read only)")
    ap.add_argument("--n-jobs", type=int, default=0, help="IDR workers (0: all cores)")
    ap.add_argument("--dry", action="store_true", help="list the events, run nothing")
    ap.add_argument("--no-backfill", dest="backfill", action="store_false",
                    help="skip the go-live backfill of the year before --start")
    a = ap.parse_args(argv)

    models = [m for m in a.models.split(",") if m]
    leads = [int(x) for x in a.leads.split(",") if x]
    truths = [t for t in a.truths.split(",") if t]
    evs = events(a.start, a.end, truths, a.backfill)

    if a.dry:
        for ev in evs:
            win = cal.window(ev.day, ev.truth)
            if ev.kind == "backfill":
                win = cal.backfill_window(a.start.year)
                year = win.test
                what = f"backfill: score {year} on {win.label}, freeze"
            else:
                year = win.test if ev.kind == "tick" else ev.day.year - 1
                what = (f"{win.label}/test {win.test}" if ev.kind == "tick" else
                        f"rescore {year}, freeze, fit {win.label}")
            last = cal.visible(ev.truth, ev.day, year).last
            print(f"{ev.day}  {ev.day:%a}  {ev.truth:7s} {ev.kind:8s} {what}  "
                  f"visible {year}: {'-' if last is None else f'to {last}'}")
        n = {k: sum(e.kind == k for e in evs) for k in KIND_ORDER}
        print(f"{len(evs)} events: {n['backfill']} backfills, {n['tick']} ticks, "
              f"{n['retrain']} retrains")
        return 0

    box = Sandbox(Path(a.root), Path(a.source))
    box.build()
    state = State(box.ops)
    for t in truths:                       # the replay starts with the 2016 … Y-1 fit in place
        st = state.stamp(t)                # (Y = the start year, whatever the truth's
        if st.train_end is None:           #  December publication date: see events())
            st.train_end = a.start.year - 1
    env = {**os.environ, "VERIFICATION_DATA_ROOT": str(box.root),
           "VERIFICATION_COUNTRY": "Tanzania"}
    logs = box.ops / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    timeline = box.ops / "timeline.csv"

    for ev in evs:
        st = state.stamp(ev.truth)
        if ev.kind == "backfill":
            backfill(box, ev, cal.backfill_window(a.start.year), models, leads, env,
                     logs, a.n_jobs, state, timeline)
            continue
        if state.done(ev.truth, ev.day):
            print(f"{ev.day} {ev.truth} {ev.kind}: done before, skipped")
            continue
        log = logs / f"{ev.day}_{ev.truth}_{ev.kind}.log"
        t0 = time.time()
        timings = {"cal_s": 0.0, "score_s": 0.0, "idr_gb": 0.0, "calibrated": [], "raw": []}
        fit_s = 0.0

        if ev.kind == "tick":
            win = cal.window(ev.day, ev.truth)
        else:                                   # rescore the finished year with its old fit
            win = cal.retrain_window(ev.day)
            if st.train_end != win.train[-1]:
                raise SystemExit(f"{ev.truth}: the stamp says the fit ends in {st.train_end}, "
                                 f"the {ev.day} retrain expects {win.train[-1]}")
        box.link_truth(ev.truth, win.train)
        last = cal.visible(ev.truth, ev.day, win.test).last
        written, ndays = (box.write_cut_truth(ev.truth, win.test, last)
                          if box.truth_src(ev.truth, win.test).exists() else (None, 0))
        prev = st.last_day
        new = written is not None and (prev is None or written.isoformat() > prev)

        if ndays == 0:
            action = f"no {win.test} truth published yet"
        elif not new and ev.kind == "tick":
            action = "no new truth: nothing to do"
        else:
            timings = score(box, ev, win, models, leads, env, log, a.n_jobs)
            action = "scored" if ev.kind == "tick" else "rescored with the full year"

        if ev.kind == "retrain":
            frozen = freeze(box, ev, win)
            st.frozen.append(win.label)
            new_win = cal.Window(win.train + (win.test,), win.test + 1)
            box.link_truth(ev.truth, new_win.train)
            # Change M would save this fit; here it is timed, then discarded. There is no
            # year-after on this machine to test it on, so it is fitted against the last
            # year (its scores are not kept).
            for m in models:
                if cal.calibrated(box.forecast_years(ev.variable, m), new_win.train):
                    cmd = [sys.executable, "-m", "calibration.run", "--variable", ev.variable,
                           "--model", m, "--leads", ",".join(map(str, leads)),
                           "--train-years", ",".join(map(str, new_win.train)),
                           "--test-year", str(win.test), "--product", ev.truth]
                    fit_s += run(cmd, env, log)
            shutil.rmtree(box.idr_dir(ev.truth), ignore_errors=True)
            st.train_end = new_win.train[-1]
            action += f"; frozen under {frozen.relative_to(box.home)}; fit {new_win.label} " \
                      f"timed ({fit_s / 60:.1f} min), discarded"

        if written is not None:
            st.last_day = max(written.isoformat(), prev or "")
        st.last_event = ev.day.isoformat()
        row = {
            "sim_date": ev.day.isoformat(), "event": ev.kind, "truth": ev.truth,
            "variable": ev.variable, "window": win.label, "test_year": win.test,
            "visible_to": written.isoformat() if written else "", "days_visible": ndays,
            "action": action,
            "calibrated": " ".join(timings["calibrated"]), "raw": " ".join(timings["raw"]),
            "calibrate_min": round(timings["cal_s"] / 60, 2),
            "score_min": round(timings["score_s"] / 60, 2),
            "refit_min": round(fit_s / 60, 2),
            "wall_min": round((time.time() - t0) / 60, 2),
            "idr_gb_peak": round(timings["idr_gb"], 2),
            "sandbox_gb": round(box.disk_gb(), 2),
            **headline(box, ev, models, leads[0], win.test),
        }
        append_row(timeline, row)
        state.save()
        state.write_status(ev.day, f"{ev.truth} {ev.kind}: {action}")
        print(f"{ev.day} {ev.truth:7s} {ev.kind:8s} {win.label}/test {win.test} "
              f"days={ndays:3d}  {action}  ({row['wall_min']} min)", flush=True)
    print(f"timeline: {timeline}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

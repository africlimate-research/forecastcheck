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

Online truth (change P, the cluster run): with ``--truth-source online`` the test year's
truth is not read from ``--source`` but downloaded day by day from the providers
(verification.ops.fetch: IMERG Late from NASA GES DISC, CHIRTS-ERA5 from UCSB CHC) as
each day becomes downloadable on the simulated date. The training years and the go-live
backfill still come from the handed-over archive.

``--step`` runs the clock one notch: it moves ``ops/clock.json`` on by ``--step-days``,
runs the events now due, downloads what is published by the new date, logs a row to
``ops/steps.csv`` and exits. A scheduler calls it every few minutes
(scripts/ops_cluster/runner.sbatch: one simulated week every 5 minutes). A step that
finds another one still running (``ops/step.lock``) exits at once.

  python scripts/simulate_operational.py --truth-source online --step --step-days 7

Online forecasts (the 2026 replay): with ``--forecast-drop DIR`` the test year's
forecasts are not handed over either. The Harmonizer runs on its own
(scripts/ops_cluster/harmonize_loop.sh, the agency's daily job) and drops one file per
run into DIR; each step first collects the runs it finished up to the simulated date
(verification.ops.collect) into ``--source``'s yearly files, then scores.

Live (go-live, the real-time run): ``--live`` makes the clock follow the real date.
``--end`` becomes today (UTC), so a clock that is behind catches up one ``--step-days``
at a time, exactly as the replay did; once the clock is on today, each step re-runs
today instead of finishing: it collects the runs harmonised since, downloads the truth
days published since, and runs an event that has become due (the stamps make a done
event a no-op). scripts/ops_cluster/live.sh calls it twice a day.

  python scripts/simulate_operational.py --live --truth-source online --step \
      --forecast-drop DIR --start 2026-01-01 ...
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from verification.ops import calendar as cal          # noqa: E402
from verification.ops.collect import collect          # noqa: E402
from verification.ops import fetch as online          # noqa: E402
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

    def template(self, truth, year) -> Path:
        """The archive file a downloaded year copies its format from: the latest
        handed-over year before it."""
        base = self.src / "truth" / truth / "gridded" / TRUTHS[truth]
        years = sorted(int(p.stem) for p in base.glob("*.nc")
                       if p.stem.isdigit() and int(p.stem) < year)
        if not years:
            raise SystemExit(f"{truth}: no archive year before {year} to copy the format of")
        return base / f"{years[-1]}.nc"

    def first_run(self, variable, model, year) -> date | None:
        """The earliest run held in the model's year (lead day 1's file), or None."""
        p = self.src / "forecast" / "gridded" / variable / str(year) / model / "24h.nc"
        if not p.exists():
            return None
        with xr.open_dataset(p) as ds:
            return date.fromisoformat(str(ds["time"].values.min())[:10])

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
def _prefixed(cmd) -> list:
    """``OPS_RUN_PREFIX`` (e.g. ``srun -p batch -c 6 -t 2:00:00``) sends a stage to another
    machine: on wits-cluster the clock and the downloads stay on the login node, which
    reaches the providers, and the scoring goes to a compute node."""
    prefix = os.environ.get("OPS_RUN_PREFIX", "")
    if prefix:
        import shlex
        return shlex.split(prefix) + list(cmd)
    return list(cmd)


def run(cmd, env, log) -> float:
    """Run one pipeline stage; returns its wall time in seconds."""
    cmd = _prefixed(cmd)
    t0 = time.time()
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n"); fh.flush()
        rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
    if rc != 0:
        raise SystemExit(f"stage failed ({rc}): {' '.join(cmd)} — see {log}")
    return time.time() - t0


def run_models(cmds: dict, env, log) -> float:
    """Run one stage per model. With ``OPS_PARALLEL_MODELS=1`` (the cluster: each goes to
    its own compute node through ``OPS_RUN_PREFIX``) they run at the same time, each
    logging to ``<log>.<model>``; otherwise one after the other into ``log``. Returns
    the wall time in seconds."""
    if os.environ.get("OPS_PARALLEL_MODELS") != "1" or len(cmds) < 2:
        return sum(run(cmd, env, log) for cmd in cmds.values())
    t0 = time.time()
    procs = {}
    for m, cmd in cmds.items():
        cmd = _prefixed(cmd)
        mlog = Path(f"{log}.{m}")
        fh = open(mlog, "a")
        fh.write(f"\n$ {' '.join(cmd)}\n"); fh.flush()
        procs[m] = (subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                     cwd=REPO), fh, mlog, cmd)
    failed = []
    for m, (proc, fh, mlog, cmd) in procs.items():
        rc = proc.wait()
        fh.close()
        if rc != 0:
            failed.append(f"{m} ({rc}) — see {mlog}")
    if failed:
        raise SystemExit("stage failed: " + "; ".join(failed))
    return time.time() - t0


def lead_groups(leads) -> list[list[str]]:
    """The lead days split into ``OPS_LEAD_GROUPS`` runs of consecutive days (default 1:
    all together). With OPS_PARALLEL_MODELS each group is its own job, so 9 lead days
    in 3 groups calibrate on 3 nodes per model instead of one after the other."""
    k = max(1, min(int(os.environ.get("OPS_LEAD_GROUPS", "1") or 1), len(leads)))
    days = [str(x) for x in leads]
    size = -(-len(days) // k)
    return [days[i:i + size] for i in range(0, len(days), size)]


def _group_key(model: str, days: list[str], n_groups: int) -> str:
    """The job's name in logs and on the banner: ``graphcast`` or ``graphcast_d1-3``."""
    if n_groups == 1:
        return model
    return f"{model}_d{days[0]}" + (f"-{days[-1]}" if len(days) > 1 else "")


def scorable_leads(box, variable, models, leads, year, upto) -> list:
    """The lead days with at least one forecast day inside the truth held to ``upto``, for
    every model that has runs in ``year``: a run of day D at lead L covers day D+L. Early
    in a year whose forecasts arrive run by run (the 2026 replay), the long leads have no
    such day yet and wait for a later tick; with a full year of forecasts, all qualify."""
    firsts = [f for f in (box.first_run(variable, m, year) for m in models) if f]
    if upto is None or not firsts:
        return list(leads)
    first = max(firsts)
    return [d for d in leads if first + timedelta(days=int(d)) <= upto]


def score(box, ev, win, models, leads, env, log, n_jobs) -> dict:
    """Calibrate and score one truth on one window; delete idr/. Returns timings, models."""
    py = sys.executable
    lead_days = [str(x) for x in leads]
    calibrated = [m for m in models
                  if cal.calibrated(box.forecast_years(ev.variable, m), win.train)]
    raw_only = [m for m in models if m not in calibrated]
    groups = lead_groups(leads)
    t = {"cal_s": 0.0, "score_s": 0.0}
    t["score_s"] += run_models(
        {_group_key("raw", g, len(groups)):
         [py, "-m", "verification.run", "--model", *models, "--variable", ev.variable,
          "--metric", *RAW_METRICS, "--lead-day", *g, "--year", str(win.test),
          "--product", ev.truth] for g in groups}, env, log)
    cmds = {}
    for m in calibrated:
        for g in groups:
            cmd = [py, "-m", "calibration.run", "--variable", ev.variable, "--model", m,
                   "--leads", ",".join(g), "--train-years", ",".join(map(str, win.train)),
                   "--test-year", str(win.test), "--product", ev.truth]
            if n_jobs:
                cmd += ["--n-jobs", str(n_jobs)]
            cmds[_group_key(m, g, len(groups))] = cmd
    t["cal_s"] += run_models(cmds, env, log)
    if calibrated:
        t["score_s"] += run_models(
            {_group_key("idr", g, len(groups)):
             [py, "-m", "verification.run", "--model", *[f"{m}-idr" for m in calibrated],
              "--variable", ev.variable, "--metric", *IDR_METRICS, "--lead-day", *g,
              "--year", str(win.test), "--product", ev.truth] for g in groups}, env, log)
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


class Truths:
    """Where the test year's truth comes from: cut from the archive (the Mac replay) or
    downloaded from the provider (the cluster run). Keeps the download totals."""

    def __init__(self, box, mode: str, models):
        self.box, self.mode, self.models = box, mode, models
        self.fetcher = online.Fetcher(box.ops / "downloads") if mode == "online" else None
        self.log = box.ops / "fetch_log.csv"
        self._tpl: dict = {}
        self.got = {"days": 0, "mb": 0.0, "s": 0.0}
        self.notes: list[str] = []          # download problems seen in this call

    def has_forecasts(self, truth, year) -> bool:
        return any(year in self.box.forecast_years(TRUTHS[truth], m) for m in self.models)

    def bring(self, truth, year, last) -> tuple[date | None, int]:
        """The year's truth up to ``last`` (what the provider has published by the
        event's date). Returns (last day held, days held)."""
        # A handed-over year is the archive's, online or not: only a year the archive
        # does not have is downloaded (a link to the archive is never rewritten).
        if self.mode == "archive" or self.box.truth_src(truth, year).exists():
            if not self.box.truth_src(truth, year).exists():
                return None, 0
            return self.box.write_cut_truth(truth, year, last)
        if not self.has_forecasts(truth, year):     # nothing to score it against
            return None, 0
        if truth not in self._tpl:
            self._tpl[truth] = online.Template.from_file(
                self.box.template(truth, year), TRUTHS[truth])
        held = online.held_days(self.box.truth_dst(truth, year))
        if last is not None and (not held or held[-1] < last):
            first = held[-1] + timedelta(days=1) if held else date(year, 1, 1)
            say(f"downloading {WHAT.get(truth, truth)}: days {first} to {last}")
        r = online.update_truth_year(truth, year, last, self.box.truth_dst(truth, year),
                                     self._tpl[truth], self.fetcher, self.log)
        self.got["days"] += r.new
        self.got["mb"] += r.mb
        self.got["s"] += r.seconds
        if r.new or "unreachable" in r.stopped:
            print(f"    {truth} {year}: +{r.new} days downloaded ({r.mb} MB, {r.seconds} s)"
                  f", held to {r.last}{'; ' + r.stopped if r.stopped else ''}", flush=True)
        if "unreachable" in r.stopped:
            self.notes.append(f"{truth}: {r.stopped}")
        return r.last, r.ndays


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
    say(f"scoring {WHAT.get(ev.truth, ev.truth)}: all of {win.test} "
        f"(go-live backfill, fit on {win.train[0]}–{win.train[-1]})")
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
        "truth_source": "archive", "fetched_days": 0, "fetch_mb": 0.0, "fetch_min": 0.0,
        **headline(box, ev, models, leads[0], win.test),
    }
    append_row(timeline, row)
    state.save()
    state.write_status(ev.day, f"{ev.truth} backfill: {action}")
    print(f"{ev.day} {ev.truth:7s} backfill {win.label}/test {win.test} days={ndays:3d}  "
          f"{action}  ({row['wall_min']} min)", flush=True)


# ── the replay ──────────────────────────────────────────────────────────────────────────
@dataclass
class Ctx:
    box: Sandbox
    state: State
    truths: Truths
    models: list
    leads: list
    env: dict
    logs: Path
    timeline: Path
    n_jobs: int
    start: date


def run_event(ev: Event, c: Ctx) -> bool:
    """Run one event unless it ran before. Returns True when it ran."""
    box, state = c.box, c.state
    st = state.stamp(ev.truth)
    if ev.kind == "backfill":
        if cal.backfill_window(c.start.year).label in st.frozen:
            return False
        backfill(box, ev, cal.backfill_window(c.start.year), c.models, c.leads, c.env,
                 c.logs, c.n_jobs, state, c.timeline)
        return True
    if state.done(ev.truth, ev.day):
        return False
    log = c.logs / f"{ev.day}_{ev.truth}_{ev.kind}.log"
    t0 = time.time()
    got0 = dict(c.truths.got)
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
    written, ndays = c.truths.bring(ev.truth, win.test, last)
    prev = st.last_day
    new = written is not None and (prev is None or written.isoformat() > prev)

    if ndays == 0:
        action = f"no {win.test} truth published yet"
        if c.truths.mode == "online" and not c.truths.has_forecasts(ev.truth, win.test):
            action = f"no {win.test} forecasts: nothing to score"
    elif not new and ev.kind == "tick":
        action = "no new truth: nothing to do"
    else:
        leads = scorable_leads(box, ev.variable, c.models, c.leads, win.test, written)
        if not leads:
            action = "no lead day has a forecast day inside the truth yet"
        else:
            say(f"scoring {WHAT.get(ev.truth, ev.truth)}: {win.test} up to {last}"
                if ev.kind == "tick" else
                f"rescoring {WHAT.get(ev.truth, ev.truth)}: all of {win.test} (yearly retrain)")
            timings = score(box, ev, win, c.models, leads, c.env, log, c.n_jobs)
            action = "scored" if ev.kind == "tick" else "rescored with the full year"
            if len(leads) < len(c.leads):
                action += f" (lead days {','.join(map(str, leads))}; the others wait)"

    if ev.kind == "retrain":
        frozen = freeze(box, ev, win)
        st.frozen.append(win.label)
        new_win = cal.Window(win.train + (win.test,), win.test + 1)
        box.link_truth(ev.truth, new_win.train)
        # Change M would save this fit; here it is timed, then discarded. There is no
        # year-after on this machine to test it on, so it is fitted against the last
        # year (its scores are not kept).
        say(f"fitting the new {WHAT.get(ev.truth, ev.truth)} calibration on "
            f"{new_win.train[0]}–{new_win.train[-1]} (yearly retrain)")
        cmds = {}
        groups = lead_groups(c.leads)
        for m in c.models:
            if not cal.calibrated(box.forecast_years(ev.variable, m), new_win.train):
                continue
            for g in groups:
                cmd = [sys.executable, "-m", "calibration.run", "--variable", ev.variable,
                       "--model", m, "--leads", ",".join(g),
                       "--train-years", ",".join(map(str, new_win.train)),
                       "--test-year", str(win.test), "--product", ev.truth]
                if c.n_jobs:
                    cmd += ["--n-jobs", str(c.n_jobs)]
                cmds[_group_key(m, g, len(groups))] = cmd
        fit_s += run_models(cmds, c.env, log)
        shutil.rmtree(box.idr_dir(ev.truth), ignore_errors=True)
        st.train_end = new_win.train[-1]
        action += f"; frozen under {frozen.relative_to(box.home)}; fit {new_win.label} " \
                  f"timed ({fit_s / 60:.1f} min), discarded"

    if written is not None and ndays:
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
        "truth_source": c.truths.mode,
        "fetched_days": c.truths.got["days"] - got0["days"],
        "fetch_mb": round(c.truths.got["mb"] - got0["mb"], 2),
        "fetch_min": round((c.truths.got["s"] - got0["s"]) / 60, 2),
        **headline(box, ev, c.models, c.leads[0], win.test),
    }
    append_row(c.timeline, row)
    state.save()
    state.write_status(ev.day, f"{ev.truth} {ev.kind}: {action}")
    print(f"{ev.day} {ev.truth:7s} {ev.kind:8s} {win.label}/test {win.test} "
          f"days={ndays:3d}  {action}  ({row['wall_min']} min)", flush=True)
    return True


# ── the clock (--step) ──────────────────────────────────────────────────────────────────
def read_clock(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def write_clock(path: Path, clock: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clock, indent=1))
    os.replace(tmp, path)


#: How the dashboard names each truth when it says what a step is doing.
WHAT = {"imerg": "rain (IMERG)", "chirts": "temperature (CHIRTS Tmax)"}
_NOW: Path | None = None            # clock.json of the running step, set by step()


def say(text: str) -> None:
    """Tell the dashboard what the running step is doing right now: downloading or
    scoring, and what. Kept in clock.json under "now"; the step's last write clears it."""
    print(f"    now: {text}", flush=True)
    if _NOW is None:
        return
    try:
        clock = read_clock(_NOW)
    except ValueError:
        return
    clock["now"] = text
    write_clock(_NOW, clock)


def next_clock(prev: date | None, start: date, end: date, step_days: int) -> date:
    """The date the next step moves to: the first step lands on ``start`` + step - 1
    (so a week from 1 Jan ends on 7 Jan), and the clock never passes ``end``."""
    nxt = (start - timedelta(days=1) if prev is None else prev) + timedelta(days=step_days)
    return min(nxt, end)


def step(a, evs, c: Ctx, truths) -> int:
    """One notch of the clock: events due, then the downloads up to the new date."""
    lock_path = c.box.ops / "step.lock"
    lock = open(lock_path, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another step is still running: skipped", flush=True)
        with open(c.box.ops / "skipped.log", "a") as fh:   # steps.csv keeps one layout
            fh.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} "
                     "busy, skipped\n")
        return 0
    clock_path = c.box.ops / "clock.json"
    clock = read_clock(clock_path)
    prev = date.fromisoformat(clock["clock"]) if clock.get("clock") else None
    if prev is not None and prev >= a.end and not a.live:
        print(f"clock at {prev}: the run is finished", flush=True)
        return 0
    t0 = time.time()
    today = next_clock(prev, a.start, a.end, a.step_days)
    write_clock(clock_path, {**clock, "clock": prev.isoformat() if prev else None,
                             "moving_to": today.isoformat(), "started_utc":
                             datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(f"── step to {today} ({today:%a}) ──", flush=True)
    global _NOW
    _NOW = clock_path
    fc = None
    if a.forecast_drop:
        # The Harmonizer runs on its own and drops one file per run; take the runs it
        # finished up to the simulated date, before anything is scored.
        say(f"collecting forecasts ({', '.join(c.models)}): runs up to {today}")
        fc = collect(Path(a.forecast_drop), c.box.src, c.models, c.leads, today,
                     engine=a.forecast_engine)
        print(f"    forecasts: +{fc.total} runs collected ({fc.seconds} s); harmonised to "
              + ", ".join(f"{m} {fc.held_to[m] or '-'}" for m in c.models), flush=True)
    ran = [f"{e.truth} {e.kind} {e.day}" for e in evs if e.day <= today and run_event(e, c)]
    # Downloads between events: the truth grows every step, scored or not.
    for t in truths:
        year = cal.window(today, t).test
        c.truths.bring(t, year, cal.downloadable(t, today, year))
    held = {t: online.held_days(c.box.truth_dst(t, cal.window(today, t).test)) for t in truths}
    row = {
        "wall_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clock": today.isoformat(),
        "note": "; ".join(ran) if ran else "downloads only",
        **{f"{t}_held_to": (h[-1].isoformat() if h else "") for t, h in held.items()},
        **{f"{t}_days": len(h) for t, h in held.items()},
        "fetched_days": c.truths.got["days"], "fetch_mb": round(c.truths.got["mb"], 2),
        "step_min": round((time.time() - t0) / 60, 2),
        "fetch_problems": " | ".join(dict.fromkeys(c.truths.notes)),
    }
    if fc is not None:
        row["fc_runs"] = fc.total
        row.update({f"{m}_fc_to": fc.held_to[m] for m in c.models})
    append_row(c.box.ops / "steps.csv", row)
    write_clock(clock_path, {"clock": today.isoformat(), "start": a.start.isoformat(),
                             "end": a.end.isoformat(), "step_days": a.step_days,
                             "finished": today >= a.end and not a.live,
                             "live": bool(a.live),
                             "next_events": [f"{e.day} {e.truth} {e.kind}"
                                             for e in evs if e.day > today][:3],
                             "updated_utc": row["wall_utc"]})
    c.state.write_status(today, f"step to {today}: {row['note']}")
    print(f"   step done in {row['step_min']} min; held "
          + ", ".join(f"{t} to {row[f'{t}_held_to'] or '-'}" for t in truths), flush=True)
    return 0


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
    ap.add_argument("--truth-source", choices=("archive", "online"), default="archive",
                    help="the test year's truth: cut from --source, or downloaded")
    ap.add_argument("--step", action="store_true",
                    help="move the clock on by --step-days, run what is due, exit")
    ap.add_argument("--step-days", type=int, default=7)
    ap.add_argument("--forecast-drop", default=None,
                    help="the Harmonizer's --local-out folder: each step collects its "
                         "finished runs dated <= the simulated date into --source")
    ap.add_argument("--forecast-engine", default="TMA-local-engine",
                    help="the engine folder inside --forecast-drop")
    ap.add_argument("--live", action="store_true",
                    help="real time: --end is today (UTC); a clock behind catches up by "
                         "--step-days, a clock on today re-runs today (new forecasts, "
                         "new truth, events now due) instead of finishing")
    a = ap.parse_args(argv)
    if a.live:
        a.end = datetime.now(timezone.utc).date()
        if a.end < a.start:
            ap.error(f"--live: today ({a.end}) is before --start ({a.start})")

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
    c = Ctx(box, state, Truths(box, a.truth_source, models), models, leads, env, logs,
            box.ops / "timeline.csv", a.n_jobs, a.start)

    if a.step:
        return step(a, evs, c, truths)
    for ev in evs:
        if not run_event(ev, c):
            print(f"{ev.day} {ev.truth} {ev.kind}: done before, skipped")
    print(f"timeline: {c.timeline}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

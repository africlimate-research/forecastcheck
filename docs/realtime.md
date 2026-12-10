# The real-time run: what runs, when, and who uses what it writes

Tanzania's verification runs live on wits-cluster since **10 Dec 2026**: the clock is the
real date, the forecasts are harmonised from ECMWF open data as they are published, and
the truth is downloaded from NASA (IMERG Late) and UCSB CHC (CHIRTS-ERA5) as it comes out.
Why it is built this way is in [OPERATIONAL_PLAN.md](../OPERATIONAL_PLAN.md) ("Go-live");
what an agency sets up for the downloads is in [live_downloads.md](live_downloads.md).
This page is the run itself.

| | |
|---|---|
| Machine | wits-cluster, checkout `~/forecastcheck-ops`, branch `feat/realtime-verification` |
| Models | IFS, AIFS single, AIFS ens (the three downloadable with no access of ours); lead days 1–9 |
| Truths | rain: IMERG Late (training: IMERG Final 2016–2025); Tmax: CHIRTS-ERA5 |
| Data folder | `data_sim_2026/` (the 2026 replay's, carried on: 2025 backfilled and frozen, 2026 scored as its truth arrived) |
| Forecast year files | `data_2026/` (read by every tick) |
| Harmoniser drop | `harmonised/` (the Harmonizer writes, ForecastCheck reads) |
| Trigger | cron on the login node, **10:00 and 14:00 UTC**: `scripts/ops_cluster/live.sh` |

## Every day: two passes

Every model is published upstream by about 09:00 UTC. The **10:00** pass does the day's
work; the **14:00** pass is the same pass again, and picks up a run or a truth day that was
late (anything already done is skipped, so a pass with nothing new takes minutes). A pass
that finds another one still running exits at once; one that finds a step running waits
for it, up to 8 h.

| # | What runs | Where | What it writes | Who uses it |
|---|---|---|---|---|
| 1 | Disk check: stops before anything if less than `OPS_MIN_FREE_GB` (50) is free | login node | a line in `live.log` | whoever watches the run |
| 2 | **Harmonise the forecasts**: for each model, today's 00z run and any run of the last 7 days not in the drop yet (`harmonize_loop.sh`, the Harmonizer's `forecast.py`). A per-run lock stops two jobs harmonising the same run | one compute node per run (`lh-*` jobs, 1–5 min each) | `harmonised/TMA-local-engine/raw/…/2026/{model}/YYYYMMDD_{lead}h.nc`, and `harmonised/.published/{model}/YYYY-MM-DD` once the run is complete | step 3 |
| 3 | **Collect**: the finished runs dated up to today join the year files (`verification/ops/collect.py`); a run is taken once, and only once its marker exists | login node | `data_2026/tanzania/forecast/gridded/{precipitation,temperature_max}/2026/{model}/{lead}h.nc`, one day longer | the calibration and scoring of the next tick |
| 4 | **Download the truth** published since the last pass (`verification/ops/fetch.py`), day by day, appended, never rewritten. IMERG Late: day D on D+1 (only Tanzania's 129×132 cells, ~60 KB a day). CHIRTS: a month around the 6th of the next | login node (the compute nodes cannot reach UCSB) | `data_sim_2026/tanzania/truth/{imerg,chirts}/gridded/…/2026.nc`, and `ops/fetch_log.csv` | the next tick |
| 5 | **The event due today**, if any (most days: none; see below) | compute nodes | scores | the dashboard |
| 6 | **Bookkeeping** | login node | `ops/clock.json` (the date, what is running now), `ops/steps.csv` (one row per pass: days held, MB downloaded, minutes, problems), `ops/status.json`, the stamps | `watch.sh`, the dashboard's banner, and the next pass (where to carry on) |
| 7 | **The dashboard**: its job (`fc-ops-dash26`, port 8511) is resubmitted if it has ended | compute node | `data_sim_2026/dashboard.where` (its node and port) | you, through the tunnel |

**On a day with no event, no score changes**: the passes only add forecasts and truth.

## When the scores change: three events

The calendar is `verification/ops/calendar.py`. An event runs on the first pass on or
after its date; its stamp makes it run once.

| Event | When | What runs | What it writes |
|---|---|---|---|
| **Rain tick** | every other Monday | 1. raw scores (MAE, bias, Pearson, Spearman) of 2026 against the IMERG days held; 2. the IDR calibration, fitted on 2016–2025 and applied to 2026; 3. calibrated scores (CRPS, ROC, reliability, cost–loss); 4. the calibrated forecasts (`idr/`) deleted. Each model's 9 lead days go to 3 compute jobs (`srun`, 6 cores, up to 8 h each) | 2026 rain scores in `diagnostics/`; a row in `ops/timeline.csv` (days scored, CRPS and bias per model, minutes); logs in `ops/logs/` |
| **Tmax tick** | when a CHIRTS quarter lands, about 6 Jan, 6 Apr, 6 Jul, 6 Oct | the same chain, Tmax against CHIRTS. The long one: hours, almost all of it the IDR fit | 2026 Tmax scores; a timeline row |
| **Yearly retrain**, per truth | once its December is complete: IMERG 1 Jan, CHIRTS 6 Jan | 1. rescore the finished year with its full truth on the old fit; 2. **freeze** it under `diagnostics_frozen/train2016-2025/`; 3. fit on one more year (2016–2026); 4. the test year becomes the new year | the finished year's final scores, never changed again; a timeline row |

A tick with no new truth since the last one writes "no new truth: nothing to do" and runs
nothing. A lead day with no forecast day inside the truth held yet (early in a year) waits
for a later tick.

## Who reads what

| Written | By | Read by |
|---|---|---|
| `harmonised/…YYYYMMDD_{lead}h.nc` + `.published/` markers | the Harmonizer (step 2) | collect (step 3) |
| `data_2026/…/2026/{model}/{lead}h.nc` | collect | calibration and scoring at each tick |
| `truth/…/2026.nc` | the downloads (step 4) | calibration and scoring at each tick |
| `idr/` (calibrated forecasts) | the calibration, inside a tick | the calibrated scoring of the same tick; then deleted |
| `diagnostics/` (current year) and `diagnostics_frozen/train…/` (finished years) | the ticks and the retrains | **the dashboard**: by default the **last 12 months** of scored days, assembled at read time from the frozen year and the current one; each full year and the year to date on request |
| `ops/timeline.csv` | each event | the dashboard (a new row clears its caches, so a page refresh shows the new tick), `watch.sh` |
| `ops/clock.json`, `ops/steps.csv`, `ops/status.json` | each pass | the dashboard's banner, `watch.sh`, the next pass |
| `ops/state.json`, the stamps (per truth: last event, last day scored, fit window, frozen windows) | each event | the next pass: what is done, which window applies |

## What comes next

| Date (UTC) | What happens |
|---|---|
| from 10 Dec 2026 | the **catch-up**: the clock was at 8 Jul (where the replay stood); the first pass steps a week at a time to today, running the rain ticks since July and the Q3 Tmax tick (6 Oct). About a day. Later passes exit while it runs |
| 21 Dec 2026 (Mon) | the first rain tick in real time: 2026 rain up to 20 Dec |
| 1 Jan 2027 | IMERG retrain: 2026 rain rescored and frozen; fit 2016–2026 |
| 4 Jan 2027 (Mon) | the first 2027 rain tick: 3 days, noisy (hence the 12-month default view) |
| 6 Jan 2027 | CHIRTS retrain: Q4 2026 lands; 2026 Tmax rescored on the full year and frozen |
| every other Monday | rain ticks: 18 Jan, 1 Feb, 15 Feb … |
| 6 Apr 2027 | the first 2027 Tmax tick (January–March) |

## How late the scores are

- **Rain**: IMERG Late is one day behind, and scores move at the next rain tick, so up to
  about two weeks.
- **Tmax**: CHIRTS is monthly and scored by quarter, so one to four months (a day in early
  January is scored in early April).
- **No calibrated forecast for tomorrow**: the calibration pairs forecasts with
  observations, so it scores the past only.

## Limits of this first version

- **The IDR is refitted at every tick.** Saving the fit once a year (change M in the plan)
  is not built: every tick refits 2016–2025 from scratch, which is correct but makes a Tmax
  tick last hours. The retrain's new fit is timed and discarded; the next tick fits it
  again.
- **Three models live.** GraphCast and FGN need a real-time source with the agency's own
  access first.
- **Training on IMERG Final, scoring on IMERG Late** (decided in the plan): two products
  that differ (correlation about 0.84 on the days checked).
- The 2025 replay (`data_sim/`) still runs beside it, on its own simulated clock.

## Operating it

On wits-cluster, from `~/forecastcheck-ops`:

```bash
SIM=data_sim_2026 scripts/ops_cluster/watch.sh      # date, next events, last scores, jobs
tail -f data_sim_2026/live.log                      # what each pass did
tail data_sim_2026/tanzania/ops/timeline.csv        # one row per event
scripts/ops_cluster/live.sh                         # one pass now, by hand (safe any time)
```

The dashboard, from your own machine (the node is in `data_sim_2026/dashboard.where`):

```bash
ssh -N -L 8511:<node>.ms.wits.ac.za:8511 wits-cluster      # then http://localhost:8511
```

- **Pause**: comment out the `ops_cluster/live.sh` line with `crontab -e`. A pass already
  running finishes its step; nothing starts after it.
- **Resume**: uncomment it, or run `scripts/ops_cluster/live.sh` once; the clock catches up
  from where it stopped, and nothing is downloaded twice.
- **A failed pass**: the next one retries. A step's own log is in
  `data_sim_2026/tanzania/ops/logs/`; a failed harmonisation leaves
  `harmonised/.published/{model}.{day}.log`, and is retried for 7 days.
- **Upgrading the code**: `git pull` between passes (not while `live.sh` runs:
  `pgrep -f ops_cluster/live.sh`).

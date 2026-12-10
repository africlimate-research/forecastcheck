# Plan: automatic, local pipeline from harmonisation to verification (CHIRPS, IMERG and CHIRTS)

## Context
New forecasts arrive every day and new observations arrive later, on their own schedule.
Today each step is started by hand, in two repos:

- **Local_Harmonizer** turns the forecasts and the observation grids into the
  `raw/…/{lead}h.nc` and `target/…/{year}.nc` layout.
- **ForecastCheck** fetches that layout, then verifies, calibrates and shows the results.

We want this to run on its own, on a local machine at the met agency, at the right
frequency and without wasted work. For now the only truths are the public grids: CHIRPS
and **IMERG** (NASA GPM, added 7 Dec 2026) for rainfall, and CHIRTS-ERA5 for Tmax and Tmin.
Rain is scored against both CHIRPS and IMERG, each on its own grid. Agency station data comes later, once we
know what each agency has.

**Requirement: after the handover, the agency depends on nothing from us.** We hand over
the archive once and install both repos on the agency's machine. From then on:
- new forecasts and new observations are downloaded **from their public upstream
  sources**, on the agency's machine;
- nothing is read from our buckets (`africlimate-verification`,
  `africlimate-ai-fcst-training`, `africlimate-ai-datalake-arco`), and no Google
  credentials of ours are needed;
- the agency does not need instructions from us to keep it running.

See "Independence after the handover" for what this changes.

### What the two explorations found
| | Fact | Where |
|---|---|---|
| Harmonizer | `forecast.py` harmonises **one initialisation** and writes `YYYYMMDD_{lead}h.nc`. It exits with code 3 if the run is not published upstream yet. It skips files that already exist and writes atomically. | `forecast.py` |
| Harmonizer | `harmonise.py` works by year, and a yearly `{lead}h.nc` is **never appended to**. From 2026 on, real-time data exists only as files dated by initialisation. | `harmonise.py` L739-747, L920-945 |
| Harmonizer | Upstream publication times, as measured: AIFS 05:30-07:02 UTC, WeatherNext/FGN about 06:52, IFS 08:41-08:58. The SLURM cron runs at 07:00, 08:00 and 09:00, with a retry at 13:00. | `jobs/crontab.txt` |
| Harmonizer | `chirps.py` skips a year it already has. `target_export.py` (CHIRTS) rewrites the whole yearly file. | `chirps.py` L475/L521, `target_export.py` L127 |
| Harmonizer | **IMERG (uncommitted, 7 Dec 2026):** `imerg.py` publishes IMERG on its own 0.1 deg cells (`tanzania_imerg_grid.nc`, 129 x 132), in **mm/hr**, day 00-00 UTC, to `target/gridded/precipitation/IMERG/`. Rain forecasts for IMERG are published on that grid under `raw/imerg/`. | `imerg.py`, `config.yaml` (`imerg`, `countries.tanzania`), `harmonise.py` |
| Bucket | Tanzania's IMERG truth 2016-2025 and rain forecasts 2016-2025 on the IMERG grid are published (all models, days 1-9). The truth is **IMERG V07B Final** and ends on **30 Sep 2025**: October-December 2025 are empty. | `gs://africlimate-verification/TMA-local-engine` |
| ForecastCheck | Fixed 7 Dec 2026: rain truth in mm/hr (IMERG) was read as mm/day, 24 times too small; readers now convert by the file's `units`. Still open: `fetch_country.sh` copies only `raw/gridded` and `raw/station`, so it skips `raw/imerg`; and ForecastCheck keeps **one** rain forecast folder, while CHIRPS (0.05 deg) and IMERG (0.1 deg) each need forecasts on their own grid. | `verification/store.py` (`obs_in_daily_units`), `scripts/fetch_country.sh` L185 |
| Harmonizer | Tanzania is configured but not committed: `countries.tanzania` (`config.yaml` L154-181), `tests/test_tanzania.py`, and `tanzania_grid.nc`, which is not in git. | |
| ForecastCheck | Nothing is incremental. `verification.run` and `calibration.run` recompute a **whole test year** and overwrite it. The IDR is **refit on 2016-2021 on every run**, although the training data never changes. | `verification/run.py` L174-280, `calibration/run.py` L180-258 |
| ForecastCheck | Calibration writes **about 3.7 GB per model, lead and year**, and `data/tanzania/idr` is already 46 GB. The dashboard reads only `diagnostics/`. | `calibration/run.py` L257 |
| ForecastCheck | A partial year is fine: forecasts and truth are paired on the dates both have, and test days with no truth come out as NaN. | `calibration/run.py` L216-219, `diagnostics.py` L456 |
| ForecastCheck | The dashboard caches its index until the app restarts (`@st.cache_resource` with no TTL), and the curves sit in an `lru_cache` keyed by path. | `ui/services/data_cache.py` L24-31, `ui/services/threshold_data.py` L195 |

**URGENT before anything runs:** the disk has **1.5 GiB free**, because `data/tanzania/idr`
holds 46 GB of calibrated forecasts. No job is running now. Step 0 frees that space, after
the user confirms.

## Frequency: the observations set the pace
A day can be scored only once it has a truth. So:

| Stage | When | Why |
|---|---|---|
| Harmonise forecasts | **Every day at 10:00 UTC, with a retry at 14:00** | Every model is published by about 09:00 UTC. Days already on disk are skipped, so a machine that was off catches up on its next run. |
| Check for new observations | **Every day**, as part of the same job (it only lists files) | Costs nothing; it is what triggers the two rows below. |
| **Rain (CHIRPS): harmonise, verify, calibrate** | **Every two weeks** (every other Monday, in the daily job), when new CHIRPS days have arrived | Scores the newest days with the **preliminary** CHIRPS, which comes every 5 days. When a month's **final** CHIRPS lands (10th-16th of the next month), the next run replaces that month's preliminary days with the final and rescores it. |
| **Rain (IMERG): harmonise, verify, calibrate** | **Every two weeks**, in the same run as CHIRPS, when new IMERG days have arrived | IMERG **Late** is published every day, about 14.5 hours after the day ends, so two weeks of rain are always ready. IMERG **Final** comes 4-5 months later (see below): which of the two the scores use is open. |
| **Temperature (CHIRTS-ERA5): harmonise, verify, calibrate** | **Every three months**, once the last month of a quarter is complete in CHIRTS: March → about 5-8 April, June → July, September → October, December → January (February if CHIRTS left out December's last days) | CHIRTS comes out once a month, with no preliminary; scoring it a quarter at a time is enough for temperature. |
| Refit the IDR on one more training year (**recalibration**) | **Once a year, per truth**, when the previous December is final: rain about 15 January, temperature with the October-December quarter | The expanding window takes in the finished year (see "Training and test windows"). |

### When CHIRPS, IMERG and CHIRTS come out (checked on the providers' servers, 7 Dec 2026)
We read the dates on CHC's public download folders (`data.chc.ucsb.edu`) for the last 14
months, and on NASA GES DISC's (`gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/`) for IMERG.

| Product | How often | When | What it covers |
|---|---|---|---|
| **CHIRPS v2.0 final** (what the IDR is trained on) | once a month | the **10th-16th of the next month**: e.g. Sep 2026 on 15 Oct, Oct 2026 on 13 Nov, Dec 2025 on 15 Jan | the whole month; the yearly NetCDF (`global_daily/netcdf/p05/chirps-v2.0.{Y}.days_p05.nc`, 1.1-1.4 GB) is rewritten the same day |
| CHIRPS v2.0 preliminary | every pentad (5 days) | about 2 days after the pentad ends: 26-30 Nov came on 2 Dec | daily files in `prelim/global_daily/`, replaced later by the final |
| **CHIRTS-ERA5** Tmax and Tmin | once a month | the **5th-8th of the next month** (one month: the 11th) | every day of the month in 10 of 11 months of 2026, but the November batch (5 Dec) **stops at 26 Nov**: its last days come in the next batch. Yearly NetCDF (`experimental/CHIRTS-ERA5/tmax/netcdf/daily/CHIRTS-ERA5.daily_Tmax.{Y}.nc`, 6.7 GB) rewritten each time |
| **IMERG Early** (`GPM_3IMERGDE.07`) | every day | about **4.5 hours** after the day ends | satellite only, no gauges |
| **IMERG Late** (`GPM_3IMERGDL.07`, V07C) | every day | about **14.5 hours** after the day ends (14:30 UTC the next day): 1-6 Dec 2026 each landed the next day at 14:26-14:30 | satellite only, no gauges; archive back to 2000 |
| **IMERG Final** (`GPM_3IMERGDF.07`, V07B; what our bucket holds) | once a month | **4-5 months after the month**: Jan 2025 on 23 Jun, Jul 2025 on 2 Dec, Aug on 22 Dec, Sep 2025 on 2 Feb 2026 | gauge-corrected. **Nothing after September 2025**: no V07 Final since 2 Feb 2026 |
| IMERG V08 (`GPM_3IMERGDF.08` …) | ? | folders created 1 May 2026 | the listing is refused without a login, so coverage is unknown; probably V07 Final's successor |

What this means for the plan (decided: **CHIRPS every two weeks, CHIRTS every three
months**):
- **Two triggers on their own schedules.** Rain is rescored every two weeks,
  temperature every quarter; neither waits for the other.
- **Rain between finals uses the preliminary CHIRPS**, from the `fixed/` folder
  (`prelim/global_daily/fixed/`), whose days sum exactly to the 5-day totals. Its
  scores are labelled **preliminary** on every file and in the dashboard.
- **The final replaces the preliminary.** Once a month's final CHIRPS lands, the next
  run rebuilds that month from the final and rescores it, and its scores lose the
  preliminary label. The preliminary scores of that month are not kept: the final is the
  record.
- **The calibration does not change.** The IDR is trained on the final CHIRPS of the
  training years, and applying it to new forecasts needs no observation. Only the
  current month's rain scores move when the final arrives.
- **"Complete quarter" means the quarter's last day is in the file**, not that a file
  was updated: CHIRTS can publish a month without its last few days. The truth check
  (change H) reads the last date present.
- **Download only the new days, not the whole year.** The CHIRTS yearly file is 6.7 GB
  per variable, rewritten every month, which is heavy for an agency line. Its daily files
  are about 25 MB each (about 0.8 GB a month per variable). CHIRPS publishes daily files
  too, preliminary and final. Change J downloads only the new days (two weeks of CHIRPS,
  or a quarter of CHIRTS, about 2.3 GB per variable), then rebuilds the current year
  locally.
- **How far scores trail the forecasts:** rain, about 1-3 weeks (preliminary), final
  up to about 7 weeks; temperature, 1-4 months (a day in early January is scored in
  early April).
- **IMERG: Late fits the two-weekly cadence, Final does not.** Late is daily and one day
  behind. Final is 4-5 months behind, and V07 Final has stopped at September 2025.
  Training on Final and scoring the current year on Late would mix two products (Late has
  no gauge correction). **Proposed, to decide with the team: IMERG Late for both training
  and scores** (2016 … Y-1 and Y), one product with no replacement step and a yearly
  retrain in early January. The cost is to re-publish IMERG 2016-2025 from Late on our
  side. The alternative, Final for both, puts IMERG scores 4-5 months behind and waits for
  V08.
- **IMERG needs a free NASA Earthdata account**, the agency's own, as for WeatherNext.
- **CHIRPS v3.0 is already on the server** (`products/CHIRPS/v3.0/`) beside v2.0, which is
  still updated. Keep watching it: if v2.0 stops, the truth changes and the IDR must be
  retrained on v3.0.

Two things are easy to mix up:
- **Applying the calibration** to the newly collected days happens **every two weeks
  for rain and every quarter for temperature**, using the model already trained on
  2016 … the previous year. It does not wait for more data.
- **Retraining the calibration** on one more year happens **once a year**. A few weeks or
  a quarter is too little next to 10 or more years of training, and it would change the
  scores of the current year as it goes.

What one rain (two-weekly) or temperature (quarterly) run recomputes:
- the IDR **application** and the scores for the **current year only**;
- nothing for past years: their scores are frozen on disk;
- the IDR **fit** only if it is not saved yet: it is the same all year (training =
  2016 … the previous year), so change M saves it at the yearly retrain and every run
  until the next retrain loads it.

At the yearly retrain the finished year joins the training years, and the new fit is
saved. Scores already computed stay frozen, labelled with their window.

Limit today: `calibration.run` only produces calibrated values for days that already have
observations (`calibration/idr.py` L649-652). So a calibrated forecast for **tomorrow**,
issued before the observation exists, is not possible yet. If the agencies want one,
that is a separate change: allow test days without observations.

The daily job does no verification at all. It harmonises forecasts and then asks two
questions: on every other Monday, have new CHIRPS days (preliminary or final) or new
IMERG days arrived?
If yes, it runs the rain chain. Every day, has a new complete quarter of CHIRTS arrived?
If yes, it runs the temperature chain.

## Independence after the handover
**Assumption:** once we have helped the agency set up its machine, it downloads every
model's new forecasts and every new month of observations **itself, from the upstream
sources**. For a gated source such as WeatherNext, it uses access it has applied for
itself; otherwise it uses a public source it can reach. It never reads our buckets: not
for the seed, which comes on a flash disk, and not afterwards.

What reads our buckets in the code today, and what replaces it:

| Part | Source today | Ours? | After the handover |
|---|---|---|---|
| IFS ens, AIFS ens, AIFS single (real time, 2026 on) | `ecmwf-open-data://` (Harmonizer `ecmwf_open_data.py`), anonymous HTTPS | no | kept as it is |
| FGN (WeatherNext 2, real time) | `gs://weathernext/…/2025_to_present/…`, opened with `token: google_default` (`utils.py` L76) | Google's, gated | the agency's **own** WeatherNext access (its key in its own environment), or a public source it can reach |
| GraphCast (2023 on) | `gs://africlimate-ai-fcst-training/graphcast_weathernext/{year}` (`config.yaml` L333-368); no daily job in `jobs/crontab.txt` | **yes** | a real-time source the agency reaches itself, chosen with them at setup |
| CHIRPS truth | `gs://africlimate-ai-datalake-arco/…/chirps-v2…zarr` (`config.yaml` L15); `years` stops at 2025 | **yes** | CHC's public files, downloaded to the machine |
| CHIRTS-ERA5 truth | `gs://africlimate-ai-datalake-arco/…/chirts-era5…zarr` (`config.yaml` L803-817) | **yes** | CHC's public files, downloaded to the machine |
| IMERG truth | `gs://africlimate-ai-datalake-arco/…/imerg/…/imerg.{year}.daily.zarr` (`config.yaml` `imerg`, read by `imerg.py`); `years` stops at 2025 | **yes** | NASA GES DISC daily files, downloaded with the agency's own Earthdata account |
| `forecast.py` output | uploads to `engine_prefix` (`gs://africlimate-verification/…`) unless `--local-out` | **yes** | always `--local-out` |
| DEM | `run_pipeline.sh` L150-156 copies `assets/dem.nc` from the bucket when it is missing | **yes** | on the flash disk; no bucket fallback |
| `fetch_country.sh` | `data_source = gs://…` in `deployments/tanzania.toml` | **yes** | `--from <local folder>` only |
| Initial seed | "or a download if the agency has bucket access" | **yes** | flash disk only |

Rules:
- **An agency config profile** for the Harmonizer (`config.agency.yaml`) holds every
  source path the agency uses, and only those: ECMWF open data, the agency's FGN and
  GraphCast sources, and the local CHIRPS, IMERG and CHIRTS files. Changing a source is an edit
  to the agency's own config, not a code change from us. A test fails if the profile
  names any `gs://africlimate-*` path.
- The runner uses only the agency's own credentials. ECMWF and CHC need none; NASA
  (IMERG) needs the agency's own Earthdata account. The runner
  refuses to start if its config or `deployments/<country>.toml` points at one of our
  buckets.
- A model whose source cannot be reached is skipped, with a clear line in the log; the
  other models still run.
- Reading a CHIRPS, IMERG or CHIRTS file needs no new code: `utils.open_dataset` already opens a
  local NetCDF file. Only a downloader is new.

To check before switching (on our side):
- CHC's and NASA's files against our datalake zarr, for one year, cell by cell. The IDR was trained
  on the datalake values.
- A new FGN or GraphCast source against the hindcast the IDR was trained on: the same
  fields, units and grid.

## Training and test windows: expanding, current year as test (decided)
Decided for the operational use case. When the current year is **Y**:
- **training = 2016 … Y-1**: every finished year is added, and none is dropped;
- **test = Y**, the current year, scored as its observations arrive (rain every two
  weeks, temperature every quarter). These are the scores the agency sees, and they are
  out-of-sample: the fit has never seen year Y.

| From | Training | Test |
|---|---|---|
| now (2026) | 2016-2025 (10 yrs) | 2026 |
| Jan 2027 | 2016-2026 (11 yrs) | 2027 |
| Jan 2028 | 2016-2027 (12 yrs) | 2028 |
| Jan 2030 | 2016-2029 (14 yrs) | 2030 |

**The yearly retrain, per truth**, once the previous December is final: CHIRPS rain when
the final December CHIRPS lands (about 15 January); IMERG rain in early January if it runs
on Late, or 4-5 months later on Final (see "When CHIRPS, IMERG and CHIRTS come out");
temperature when the October-December
quarter of CHIRTS is complete (about 5-8 January, or early February if CHIRTS left out
December's last days). In that order:
1. rescore Y-1 one last time with its final truth, still with the old fit;
2. **freeze** Y-1's scores, labelled with their window (`train2016-{Y-2}/`);
3. refit on 2016 … Y-1 and save the fit (change M);
4. recompute Y so far with the new fit. The days of Y before the retrain were first
   scored with the old fit; they are replaced, so all of Y ends with one fit.

Rules:
- **Models with gaps** are calibrated if they have **at least 3 training years**;
  otherwise they are scored raw only, and the run says why.
- **Scores stay honest.** Each score file records its training window (an attribute,
  plus a folder level such as `train2016-2025/`). A frozen year is never rescored, and
  a year in training is never scored again as a test year. The dashboard opens on the
  last 12 months (below), with each full year and the year to date on request.
- **Today's Tanzania results** (trained on 2016-2021, tested on 2022 and 2024) are kept as
  their own window, not mixed in.

**What the dashboard shows by default: the last 12 months (decided 7 Dec 2026).** Right
after the yearly retrain the test year Y is almost empty: in late January 2027 it holds
two or three weeks of preliminary CHIRPS rain, no IMERG Final (4-5 months behind) and no
CHIRTS (January-March lands in early April). Scores on so few days are noisy, rare
thresholds have almost no events, and a part-year covers only some seasons. So the
default view is a **rolling window of the last 12 months of scored days**, e.g. in
February 2027: March-December 2026 plus January 2027.
- Every day in it is out-of-sample: the 2026 days were scored with the fit trained on
  2016-2025, the 2027 days with the fit on 2016-2026. Each day keeps the score it got
  under its own window; nothing is rescored to build the view.
- It always spans every season, so it stays comparable from one month to the next.
- The view is built at read time from the daily scores already on disk (the frozen Y-1
  and the current Y), so it needs no extra pipeline run.
- Also on offer: each full year (frozen, under its window) and Y "year to date". A
  threshold curve (ROC, reliability, cost-loss) is drawn only when its view has enough
  events; otherwise the sample box says how many it has.
- The dashboard says which windows the 12 months mix (e.g. "Mar 2026-Jan 2027: 10 months
  trained 2016-2025, 1 month trained 2016-2026").

**The test set grows, the view does not.** The pipeline still scores calendar years: the
test year Y grows as its truth lands (in the replay, rain went from 5 days on 6 Jan to 273
by October). What changes is only which scored days the dashboard averages. The 12 months
end at the last day with published truth, not at today: with IMERG Final ending on
30 Sep 2025, rain's 12 months are Oct 2024-Sep 2025.

**The go-live backfill (decided 8 Dec 2026).** On the first run there is no previous year
scored yet, so the 12 months would hold only the first days of Y. So the first run of each
truth also scores **Y-1 once, with a fit on 2016 … Y-2**, and freezes it under
`train2016-{Y-2}/`. That is honest out-of-sample testing: the Y-1 forecasts are real
archived runs and the fit never saw Y-1. It is the score the system would have produced
had it run through Y-1, except that it uses the final truth. It runs once Y-1's December
is published (CHIRTS: its Q4 date, 6 January). Only once: from the next January on, the
previous year is the system's own real-time year, frozen at the retrain. Cost: one extra
fit and scoring pass per truth (see "Result of the replay").

**Built (8 Dec 2026, `feat/ops-simulation`).** The view is assembled at read time from
what is on disk, never rescored (`verification/rolling.py`):
- **mean scores** (CRPS, MAE, bias, SEEPS): each month from the year it belongs to, the
  12-month mean weighted by each month's scored days. The summary files now store those
  days (`month_days`); older files fall back to the month's calendar length. Checked on
  the replay's 2025 rain MAE: equal to a direct run to float32 precision;
- **ROC and cost-loss**: the by-region ROC counts already have a month axis, so a month is
  taken from its year and summed. Exact; on the replay's 2025 files, identical to 2025;
- **reliability**: the by-region counts have a day axis, so the days of both years are
  joined. Each year bins probabilities into its own quantile bands, so the i-th point
  groups the i-th band of each year. Still exact reliability points, with the bootstrap
  over the joined days;
- **not offered for correlations** (Pearson, Spearman): a year's per-cell correlation
  cannot be rebuilt from monthly ones, so they stay per calendar year;
- the dashboard: "Last 12 months" is the first and default choice of every year selector
  (sidebar, overview, threshold pages), with a line saying which months come from which
  year's scores. "All years" and the seasonal tab's multi-year blend use calendar years
  only, since the 12 months overlap them;
- the backfill is in the replay driver (`scripts/simulate_operational.py`, on by
  default, `--no-backfill` to skip), with `calendar.backfill_window` and `backfill_day`.
  The agency's runner (change A) does the same on its first run.

Training years each model has for the 2026 test year (read from
`data/tanzania/forecast/gridded/` on this Mac):

| Model | Rain | Tmax | In 2026 |
|---|---|---|---|
| GraphCast | 10 (2016-2025) | 10 | calibrated |
| AIFS single | 10 | 10 | calibrated |
| AIFS ens | 8 (2016-2023; no 2024-2025) | 8 | calibrated: real time from 2026 gives it a test year |
| IFS | 7 (2018-2022, 2024-2025; no 2023) | 7 | calibrated |
| FGN | 4 (2022-2025) | 4 (2022-2025) | calibrated (rain and Tmax) |

Why this window: it uses the most data, so rare thresholds (heavy rain, high heat) get
the most training cases, and every year's scores are out-of-sample as they are made.
Considered and not chosen: a rolling 6-year window, and an expanding window that held out
2 complete test years.

Risks to watch:
- **The fit grows every year** (about +10 % a year at first), on a local machine. Saving
  the fit once a year (change M) keeps that cost to one fit a year.
- **A model upgrade is absorbed slowly**: years of the old version keep their weight in
  training. If a model changes a lot, a later training start (`train_start`) for that
  model is the lever.

### Settings, per country, in `config/verification.toml`
```toml
[Tanzania.windows]
train_start     = 2016   # training = train_start … Y-1; test = the current year Y
min_train_years = 3
```
- `run_pipeline.sh` derives the years from the date and the latest final December of each
  truth, so nothing is edited by hand at the turn of the year.
- This replaces the fixed `TRAIN_YEARS` / `LAST_TRAIN_YEAR`.
- Without a `[windows]` section, the fixed 2016-2021 rule applies.

### Still open for the team
1. The minimum of 3 training years before a model with gaps is calibrated? (Proposed:
   yes.)
2. Keep old scores frozen under their window? (Proposed: yes.)

   | Choice | Last year's scores after the retrain | Problem |
   |---|---|---|
   | **Keep them frozen** (proposed) | Kept, labelled "trained 2016-2024" for 2025. The dashboard opens on the last 12 months; each full year on request. | A little more disk and one more selector. |
   | **Recompute them with the new fit** | Not honest: the year is now inside the training data, so the scores would look better than the calibration really is. | Inflated skill. |
   | **Delete them** | Gone. | No track record, and no way to show whether a model or the calibration improved. |

   Freezing keeps every score out-of-sample and tied to the fit that produced it, and a
   number an agency has already reported never changes later.

## Design: one runner, two triggers
A new script, **`scripts/operational.sh`**, in ForecastCheck (the last stage, which owns
the dashboard). It takes the Harmonizer's location from `HARMONIZER_DIR` and runs these
stages, each safe to repeat:

1. **forecasts**: for each model of the country, call the Harmonizer's `forecast.py`
   with the agency config profile, for every initialisation from the last one on disk
   up to today, always with `--local-out`. It downloads from the upstream sources
   directly (see "Independence after the handover"). Exit code 3 means "not published
   yet": stop for that model and let the retry pick it up. A source that cannot be
   reached: skip that model and log it.
2. **truth check**, one per truth, against CHC's upstream files (not our datalake),
   each with its own stamp:
   - CHIRPS, **every other Monday**: the last preliminary day and the last final month,
     against `data/{country}/ops/chirps_last` (both values);
   - IMERG, **every other Monday**: the last day published (Late, or Final per the
     decision), against `data/{country}/ops/imerg_last`, from NASA GES DISC;
   - CHIRTS, **every day**: the last complete quarter (its last day present), against
     `data/{country}/ops/chirts_last_quarter`.

   If neither is new, stop here. Otherwise only the truth that is new goes on.
3. **truth**: download only the new days from CHC into `data/{country}/ops/upstream/`
   (resumable): the preliminary and any new final CHIRPS days, the new IMERG days (from
   NASA, with the agency's Earthdata account), or the new CHIRTS quarter. Then
   re-harmonise the **current year only** from those local files: CHIRPS with
   `chirps.py --overwrite --year Y`, taking the final where it exists and the
   preliminary after it; IMERG with `imerg.py --overwrite --year Y`; CHIRTS with
   `target_export.py --year Y`.
4. **fetch**: `./scripts/fetch_country.sh --from <harmonizer local_out>/TMA-local-engine --apply`.
   A local folder only, never a `gs://` source.
   It is rsync, so only new files are copied. Its file filter (`/[0-9]{4}/(models)/[^/]+\.nc$`)
   already takes the dated files.
5. **rollup** (new, on ForecastCheck's side): rebuild the current year's `{lead}h.nc` in
   `data/` from the dated files (see "How new data is appended" below).
6. **verify**: `./scripts/run_pipeline.sh --year <current year> --no-keep-idr
   --variable <the truth that is new>`: rain after a CHIRPS or IMERG update (every two
   weeks; each scored on its own grid),
   Tmax after a CHIRTS update (every quarter), at the default leads, with the saved fit
   (change M). Rain scores on preliminary days are labelled preliminary. When the
   previous December is final for that truth, this stage runs the yearly retrain first
   (see "Training and test windows").
7. **stamp and refresh**: write the new dates to that truth's stamp, and write
   `status.json` (time of the last run, the days scored per truth and whether they are
   preliminary or final, any errors). The dashboard picks up the new
   results on its own (change C below).

Safeguards, all inside the runner:
- a lock (`mkdir data/{country}/ops/lock`), so two runs never overlap;
- a **disk check** that stops before a stage when less than `OPS_MIN_FREE_GB` is free
  (20 by default) and says so in the log;
- one log per day in `data/{country}/ops/logs/`;
- exit codes a scheduler can act on.

Triggers, shipped as files the agency installs once:
- **macOS**: `ops/launchd/org.africlimate.forecastcheck.plist`, which uses
  `StartCalendarInterval` for 10:00 and 14:00 UTC. launchd runs a missed job when the Mac
  wakes.
- **Linux**: `ops/cron.txt`, with two lines, or a systemd timer with `Persistent=true`.

## How new data is appended to the existing data
No file is ever appended to in place. Past years are closed and never touched. Only the
**current year** is rebuilt, from small daily pieces, and written atomically (a temporary
file, then a rename), so an interrupted run never leaves a half-written file.

**Forecasts.** Checked in the Harmonizer code:
- The hindcast (`harmonise.py`) writes one file per lead for a whole year:
  `raw/gridded/{var}/{year}/{model}/{lead}h.nc`.
- Real time (`forecast.py`) writes **one small file per initialisation**, in the same
  folder: `raw/gridded/{var}/2026/{model}/20261204_24h.nc`, `…_48h.nc`, and so on. It
  never touches the year file. `harmonise.py` L713-719: "dated files a year file must not
  repeat".
- ForecastCheck reads only `{lead}h.nc`. So for the current year it sees nothing until
  the dated files are joined.
- **Rollup** (new, `python -m verification.rollup --year Y`, run by the runner after the
  fetch): for each variable, model and lead, it joins `Y*_{lead}h.nc` along time,
  together with the year file's days if the year began as hindcast, into
  `data/…/{Y}/{model}/{lead}h.nc`. It sorts by date and drops duplicates (a dated file
  wins over the year file), then writes atomically.
- The dated files stay where they are, so the rollup can always be rebuilt.
- The bucket and the Harmonizer keep their layout: the joined file exists only in
  ForecastCheck's `data/`. One day is about 1-10 MB per variable and model, and a full
  rebuild is a few hundred small reads, seconds to a minute.

**Observations.** Both are read from the files downloaded from CHC in stage 3, never
from our datalake.
- CHIRPS: `chirps.py --overwrite --year Y` rewrites the current year's `{Y}.nc` every
  week: final days for the months that have them, then preliminary days up to the latest
  pentad. A `source` variable (or attribute per day range) records which days are
  preliminary. Today it skips a year it already has (`chirps.py` L475/L521),
  hence `--overwrite`, for the current year only.
- IMERG: `imerg.py --overwrite --year Y` rewrites the current year's `{Y}.nc` on
  IMERG's own grid, in mm/hr; ForecastCheck converts it by its `units` when it reads it.
- CHIRTS: `target_export.py --year Y` already rewrites the whole year.
- The fetch then replaces `data/{country}/truth/…/{Y}.nc`, because rsync copies the
  changed file.

**Scores.** `run_pipeline.sh --year Y` recomputes the current year and overwrites its
outputs. Past years' scores stay as they are. On 1 January the finished year becomes a
closed year like the others, and a new current year starts.

## Starting point: an initial handover from us to the agency, on a flash disk
Before automation can start, the agency's machine needs the archive: we give them what we
have. That is a **one-off seed**, and the agency's own downloads then keep it up to date.
**The agency never downloads the seed from our bucket**: it comes on a flash disk or an
external disk.

- **Contents**: the country's bucket folder, as it stands, for Tanzania
  `gs://africlimate-verification/TMA-local-engine`:
  - hindcasts: every model from 2016 to the latest full year, in `raw/`;
  - the current year's dated forecast files up to the handover date, because upstream
    may not keep old runs (step 1 measures how long ECMWF open data keeps them);
  - observations: CHIRPS, IMERG and CHIRTS in `target/`, the current year included;
  - the rain forecasts on both grids: `raw/gridded/` (CHIRPS) and `raw/imerg/` (IMERG);
  - the DEM, in `assets/`;
  - the reference grid (`tanzania_grid.nc`), which is not in git.

  About 31 GB with Tmin. No `idr/` or `diagnostics/`: the agency computes those itself.
- **Software on the same disk**: both repos at pinned commits, and the conda environment
  (conda, packed). Installing then needs no access to us.
- **Carrier**: a flash disk or an external disk only. On the Tanzania page, step 7 (copy
  from a pen drive) is the agency's path. Step 7b (download from the bucket) is marked as
  being for our own machines.
- **New: `scripts/make_handover.sh <country> <dest>`** runs **on our side**, the only
  place that reads our bucket, and writes the disk:
  1. `gcloud storage rsync` the country folder into `<dest>`;
  2. write `HANDOVER.txt` with the date, the source, each model's years and leads, and
     the size;
  3. write `MANIFEST.sha256`, so the agency can check the copy (`shasum -c`).
- **On the agency side**: `shasum -c MANIFEST.sha256`, then `fetch_country.sh --from
  <drive> --apply` (already exists), then `operational.sh` once. No `gcloud` is needed.
  That first run includes the go-live backfill of the previous year, so the dashboard
  opens on a full 12 months.
  The runner's catch-up starts from the last forecast on disk, so nothing between the
  seed's date and today is lost or downloaded twice.
- **Repeating the handover** (a refreshed seed, or one the other way, from the agency to
  us) uses the same script and the same `--from` path. Whether and how often is the open
  question below.

## After the handover: is the agency's machine up to the daily downloads?
The seed is static. From then on the machine downloads and harmonises new forecasts
itself, and the ensembles are the heavy part: the IFS and AIFS ensembles are read
member by member from `ecmwf-open-data` as GRIB. A harmonised day is small; the download
behind it is not.

What we already know (from the Harmonizer):

| Model | Harmonising cost seen so far | Source |
|---|---|---|
| FGN | 53 s a day, 601 MB RAM, limited by the network | `fgn_daily.sbatch` |
| IFS, AIFS (ECMWF open data) | the daily job reserves 4 CPU and 16 GB RAM | `ecmwf_daily.sbatch` |
| IFS (archive) | about 290 s a day | `local_out/logs/ifs.log` |
| GraphCast (archive) | about 61 s a day | `local_out/logs/graphcast.log` |

Still to measure, per model and per day: **MB downloaded, minutes, peak RAM**.

**Measure first (in step 1).** Run `forecast.py` for one initialisation of each model on
Tanzania, on this Mac and under `/usr/bin/time -l`. Record download volume, time and peak
RAM, then derive a requirements table for the docs:
- minimum and recommended CPU, RAM and free disk (seed plus a year of growth, plus
  working space): the ForecastCheck side is measured, see "Machine requirements";
- bandwidth: the daily volume, the hours that volume takes on a 2, 10 and 50 Mbit/s line,
  and a monthly data cap.

**New: `scripts/check_machine.sh`**, run before the handover and again at installation:
- the tools are there: conda env and `rsync` (no `gcloud`);
- every upstream source can be reached with the agency's own access: ECMWF open data,
  CHC, NASA GES DISC (with the agency's Earthdata account), and the FGN and GraphCast
  sources chosen at setup;
- CPU count, RAM and free disk, against the table;
- a **live test**: download and harmonise one real day per model, time it, and project
  the daily and monthly volume;
- a plain verdict per model: OK, slow (fits the window between 10:00 and the next day),
  or too heavy.

**When a machine cannot keep up**, nothing is fetched from us; every model is still
downloaded on the agency's side. The options are the agency's:
- run the heavy model less often, for example the ensembles every other day;
- leave it out on that machine (`OPS_MODELS` lists the models the runner runs);
- move the runner to a larger machine.

`check_machine.sh` says which models fit, so the choice is made at setup.

## Machine requirements: memory, storage and time (measured 7 Dec 2026)
Measured on this Mac (14 cores, 24 GB RAM) for Tanzania, one model and one lead
(GraphCast, day 1, training 2016-2024, test 2025), each stage as its own process group
(parent plus joblib workers, RSS summed every second):

| Stage, one model and one lead | Peak RAM | Time (14 cores) | Writes |
|---|---|---|---|
| Rain calibration (IMERG grid, 17,028 cells) | 7.8 GB | 2 min | 0.9 GB `idr/` |
| Rain scoring (raw + calibrated) | 5.2 GB | 34 s | 48 MB `diagnostics/` (58 MB for a full year) |
| Tmax calibration (0.05 deg, 68,112 cells) | 8.8 GB | **21 min** | 2.2 GB `idr/` |
| Tmax scoring (raw + calibrated) | 5.5 GB | 1.7 min | 77 MB `diagnostics/` |

**Memory.** The stages run one after another, so the peak is the largest one: about
9 GB for the calibration, plus the forecast download and harmonising, whose ECMWF job
reserves 16 GB (not yet measured: step 1). Fewer workers (`--n-jobs`) lower the
calibration's RAM and lengthen it (not measured).
- **Minimum 16 GB RAM, recommended 32 GB**; 8 cores or more.

**Storage**, rain and Tmax, five models, lead days 1-9:

| Item | Size |
|---|---|
| Seed (flash disk): forecasts 2016-2025 and truths | 18 GB (24 GB with Tmin) |
| New forecasts | about 3 GB a year (2.1 GB measured for 2025 with AIFS at 91 runs a year; both AIFS daily in real time) |
| New truths | under 0.1 GB a year (IMERG 9 MB, CHIRPS about 25 MB, CHIRTS 57 MB per variable) |
| Scores (`diagnostics/`), kept and frozen | about 6 GB a year (58 MB rain + 77 MB Tmax per model, lead and year) |
| Calibrated forecasts (`idr/`) | 0.9 GB rain, 2.2 GB Tmax per model, lead and year: **about 140 GB a year if kept**, so they are deleted after scoring (`--no-keep-idr`, change B), leaving about 3 GB of working space |
| Downloads in progress | a few GB (CHIRTS daily files about 25 MB each; a CHIRPS yearly file 1.1-1.4 GB) |
| Saved IDR fits (change M) | not measured yet: measure when M is written |

Totals: about 33 GB at the end of the first year, then **about 9 GB more each year**
(70 GB after five years).
- **Minimum 100 GB free, recommended 250 GB** (ten years, Tmin, the saved fits and
  room for a rebuild). `OPS_MIN_FREE_GB` stops a stage before the disk fills.

**Time, and why change M matters.** All five models and nine leads: rain calibration
about 1.5 h and scoring about 25 min; **Tmax calibration about 16 h** and scoring about
1.3 h. Refitting at every run would cost 2 h every two weeks for rain and 17 h every
quarter for Tmax. With change M the fit is paid once a year, at the retrain; each run only
applies it (the time to apply a saved fit is to be measured with M).

**The simulation here** (GraphCast and IFS, day 1): about 5 min per rain tick and 45 min
per temperature tick, so about 2.3 h for 26 rain ticks, 3 h for 4 temperature ticks, and
about 1.5 h for the January retrains: **about 7 h** in all, with at most 3 GB of `idr/` at
a time.

## Open question: periodic data handover with the agencies (undecided)
We do not know yet whether to agree a periodic handover with each agency, of its
**hindcasts** (the agency's own forecasts over past years) and its **observations**
(gauges, gauge-corrected grids). This round must not depend on that decision:

- The automated chain runs on public data only: the harmonised models, then CHIRPS,
  IMERG and CHIRTS.
- A handover, whenever it happens, comes in through the path that already exists:
  `fetch_country.sh --from <folder>`, from a flash disk or a shared folder, never from
  our bucket. That command **adds** files to what is in `data/`. The next rain or
  temperature run then scores them along with the rest (`run_pipeline.sh` scores every
  truth on disk).
- The runner only needs to watch a drop folder: `OPS_HANDOVER_DIR`, unset by default.
  When it is set and holds new files, the runner fetches them `--from` that folder and
  forces a run of both truths. That works for an ad-hoc handover and for a periodic one
  alike.
- Still to decide with each agency:
  - whether there is a handover at all, and how often (monthly, seasonal, yearly);
  - what format and layout, and who converts it to the bucket layout;
  - whether hindcasts become a model alongside the others;
  - what may leave the agency's machine.

## Simulate it here first: a replay of 2025 (decided)
Before anything reaches an agency, the whole cadence is tried on this Mac. There is no
2026 data here, but 2016-2025 forecasts and truths are on disk, so the simulation
**replays 2025 as if it were the current year**: training 2016-2024, test 2025. A
simulated clock lets the pipeline see only the truth CHC had published by each date. The
replay ends with the January 2026 retrain (training 2016-2025).

**Scope (decided):** GraphCast and IFS, lead day 1, rain and Tmax (CHIRTS), all of 2025
plus the January 2026 retrain. It can be widened afterwards.
**Branch (decided 7 Dec 2026):** the simulation is built on its own new branch,
`feat/ops-simulation`, cut from `feat/tanzania` after `9a3203a` (the IMERG scoring it
relies on). Nothing of it goes on `feat/tanzania`.
**Rain truth on this Mac: IMERG only** (decided 7 Dec 2026). The CHIRPS truth and the
rain forecasts on the CHIRPS grid were deleted here for disk; CHIRPS stays in the plan for
the agencies. What is on disk: IMERG V07B Final 2016-2025 (it **ends on 30 Sep 2025**) and
the rain forecasts on the IMERG grid 2016-2025 (4.2 GB), both from our bucket. So the
replay scores rain on January-September 2025 only, and its January 2026 rain retrain fits
on 2016 to September 2025.
**Disk (decided):** `data/tanzania/idr` (46 GB) is deleted first (step 0); 6.3 GiB were
free on 7 Dec 2026.

What makes it possible, checked in the code:
- `VERIFICATION_DATA_ROOT` (`verification/config.py` L88-95) moves every read and write
  (`forecast/`, `truth/`, `idr/`, `diagnostics/`) to another root. The simulation runs in
  its own sandbox, `data_sim/`, and never touches `data/tanzania/diagnostics`.
- `calibration.run` takes `--train-years` and `--test-year`, and pairs the test year's
  forecasts with its truth by an inner join on dates. A **truncated truth file** is
  enough to hide the days not yet "published".
- `verification.run` handles a partial year: days with no truth come out NaN.

How it works:
- **Sandbox** `data_sim/tanzania/` (git-ignored):
  - `forecast/` and `assets/` are symlinks to the real ones;
  - the truths for 2016-2024 are symlinks;
  - 2025's truth is written **truncated** to what was available on the simulated date.
    IMERG days appear on the dates NASA's Late would have published them (the next
    day); the values are the Final we have, the closest stand-in on disk.
- **Clock**: from 2025-01-01 to 2026-01-20, merging three kinds of event:
  - rain ticks, every other Monday (26 in 2025);
  - temperature ticks, when a CHIRTS quarter lands (4);
  - the retrain, for each truth.
- **Each tick**:
  1. update the truncated truth;
  2. run `calibration.run --model M --leads 1 --train-years <window> --test-year 2025`;
  3. score the raw and calibrated forecasts;
  4. **delete the tick's `idr/` files** (the planned `--no-keep-idr`);
  5. update the stamps and `status.json`.
- **The January 2026 retrain, for each truth:**
  1. rescore 2025 with its full final truth;
  2. freeze 2025's scores under `train2016-2024/`;
  3. fit on 2016-2025.

  There is no 2026 data to test the new fit on, so the replay logs the fit and stops.
- **Timeline** `data_sim/tanzania/ops/timeline.csv`, one row per tick: simulated date,
  truth, days visible (final / preliminary), models calibrated or raw, wall time, disk
  used, and CRPS and bias per model.
- **Dashboard**: `VERIFICATION_DATA_ROOT=data_sim streamlit run ui/app.py` shows 2025
  filling in.

**Not simulated:**
- CHIRPS (not on this Mac), and real IMERG Late values (the Final stands in for them);
- the daily forecast downloads (2025's forecasts are already on disk);
- saving the fit (change M). The replay measures the refit time that M would save.

Code (change N, ForecastCheck), written as the first real pieces of the runner, not
throwaway:
- `verification/ops/calendar.py`: release dates (IMERG Late: the next day; CHC's measured
  dates, otherwise the
  15th for the CHIRPS final, the 6th after a quarter for CHIRTS, pentad end + 2 days for
  the preliminary), rain and temperature ticks, the window and when a retrain is due.
  Unit-tested.
- `verification/ops/state.py`: stamps and `status.json`.
- `scripts/simulate_operational.py`: the driver above, with `--start`, `--end`,
  `--models`, `--leads` and `--dry` (which lists the ticks without running anything).
- `tests/test_ops_calendar.py`:
  - 26 rain ticks and 4 temperature ticks in 2025;
  - window 2016-2024 / 2025 until mid-January 2026, then 2016-2025 / 2026;
  - FGN calibrated on 2022-2024 (3 years, the minimum) for rain and Tmax;
  - a truncated truth holds exactly the days available on its date.

### Result of the replay (run 7-8 Dec 2026)
`scripts/simulate_operational.py` replayed 1 Jan 2025 - 20 Jan 2026 for GraphCast and IFS,
lead day 1, rain against IMERG and Tmax against CHIRTS: 34 events, written to
`data_sim/tanzania/ops/timeline.csv`. What it showed:

- **The cadence works.** The rain truth grew by 14 days at every rain tick (5, 19, 33 …
  271, 273 days); the Tmax truth by a quarter at each temperature tick (90, 181, 273,
  365). An event before any truth is published (6 Jan 2025, CHIRTS) says so and runs
  nothing.
- **"Nothing new, nothing done."** From 27 Oct 2025 the rain ticks found no new IMERG
  (V07B Final stops on 30 Sep 2025) and ran nothing, in 0 s. A second run of the replay
  skipped every event (the stamps say they are done).
- **The yearly retrain works, per truth, on its own date**: IMERG on 1 Jan 2026, CHIRTS on
  6 Jan. Each rescored 2025 with its full truth on the old fit (2016-2024), froze the
  scores under `diagnostics_frozen/train2016-2024/`, then fitted 2016-2025. The window
  moved to test 2026 the same day; with no 2026 data here, the January 2026 ticks say so.
- **Frozen scores are the real ones**: the frozen 2025 rain CRPS equals a direct run on the
  full 2025 truth outside the replay (annual CRPS identical to the last digit).
- **`idr/` never stays**: empty after every event. The peak during an event was 1.4 GB for
  rain and 4.6 GB for the Tmax retrain (two models). The sandbox ended at 0.6 GB.
  `data/tanzania/diagnostics` was not touched.
- **Time per event** (14 cores, two models, one lead): a rain tick 2.6-3.8 min (it grows
  with the test days); a Tmax tick 26-34 min; the IMERG retrain 7 min (refit 3.3 min); the
  CHIRTS retrain 76 min (refit 39 min). About **4 h of compute** for the whole year. The
  July Tmax tick shows 427 min because the Mac slept for 6.5 h on a flat battery: a real
  runner needs mains power and sleep disabled.
- **Refitting dominates**: in a Tmax tick ~95 % of the time is the IDR fit on 2016-2024,
  the same fit every quarter. Change M (save the fit at the retrain, apply it at each
  tick) removes it.
- **Scores through 2025**, lead day 1, calibrated CRPS / raw bias:
  - rain (mm/day): noisy on the first weeks (CRPS 2.0-3.0 on 5-90 days), settling at
    1.72 (GraphCast) and 1.80 (IFS) on Jan-Sep; bias +0.2 to +0.25. That noise is why
    the dashboard opens on the last 12 months;
  - Tmax (degC): CRPS 0.60 (GraphCast) and 0.73 (IFS) on the full year; raw bias -2.7
    and -2.1 (both models' daily max run cold against CHIRTS-ERA5), which the IDR removes.

**The go-live backfill and the 12-month view (run 8 Dec 2026).** The replay now starts
with the backfill: 2024 scored with a fit on 2016-2023 and frozen under
`diagnostics_frozen/train2016-2023/`, IMERG on 1 Jan 2025 and CHIRTS on 6 Jan 2025 (when
its Q4 2024 lands), each before that day's tick.
- Time: **3.9 min (rain)** and **34 min (Tmax)**, 366 days each, `idr/` emptied after.
  Disk: +276 MB of frozen scores.
- 2024 scores, lead day 1, calibrated CRPS / raw bias: rain 1.96 / +0.42 (GraphCast) and
  2.05 / +0.36 (IFS) mm/day; Tmax 0.63 / -2.75 and 0.76 / -1.92 degC.
- The dashboard's last 12 months, calibrated CRPS: rain **Oct 2024-Sep 2025: 1.78
  (GraphCast), 1.86 (IFS)** mm/day, between 2024 (1.96, 2.05) and Jan-Sep 2025 (1.72,
  1.80); Tmax Jan-Dec 2025: 0.60 and 0.72 degC. The rain ROC counts of the 12 months
  equal Oct-Dec 2024 plus Jan-Sep 2025 exactly.
- The replay's 2025 files predate `month_days`, so their months are weighted by calendar
  length; where a model misses days (IFS) the 12-month CRPS of a full year then differs
  slightly from the year's own (Tmax 0.723 against 0.730). Files written from now on carry
  the days and are exact.

**Found and fixed by the replay:** a retrain took its years from the stored stamp, which
the replay's start had set one year short for CHIRTS (its December 2024 lands on 6 Jan
2025, after the 1 Jan start), so it rescored 2024 instead of 2025. The retrain now takes
its years from its own date (`calendar.retrain_window`) and stops if the stamp disagrees;
a test covers it. A truth year cut short is written with only its published months (9
for IMERG 2025, not 12 with three empty).

## The live replay on the cluster: truth downloaded online (change P, decided 8 Dec 2026)

The replay above cut the 2025 truth from files we already had. This one pretends
`wits-cluster` (the Wits mscluster) is the agency's machine on go-live day, 1 Jan 2025.
What an agency sets up for the downloads (Earthdata account, `~/.netrc`, firewall,
`python -m verification.ops.check`) is written for them in
[docs/live_downloads.md](docs/live_downloads.md).

- **Handover (simulated).** The machine receives the code and the harmonised past only:
  truth 2016-2024 (IMERG, CHIRTS Tmax), the forecasts 2016-2025 (GraphCast, IFS, lead
  days 1-9; the 2025 ones stand for "the new forecasts that have arrived", there is no
  live forecast feed here) and the assets. The first run (9 Dec) scored lead day 1 only
  and is kept in `data_sim_lead1`; the run since scores every lead day, each model's
  nine split over three compute jobs (`OPS_LEAD_GROUPS`). `scripts/ops_cluster/handover.sh` copies them,
  writes `HANDOVER.txt` (sha256 of each file) and checks that no 2025 truth came along.
- **Code.** Written on the Mac, on branch `feat/ops-cluster` (from `feat/ops-simulation`),
  pushed; the cluster only clones and pulls it. Nothing is edited on the cluster.
- **Truth.** 2025 exists on the cluster only through `verification/ops/fetch.py`:
  - IMERG Late daily V07 from NASA GES DISC, through its OPeNDAP server: only our 129×132
    cells come down (~60 KB a day instead of 27 MB); Earthdata login from `~/.netrc`;
    stored in mm/hr like the archive. Day D is downloadable on D+1.
  - CHIRTS-ERA5 Tmax from UCSB CHC, one 26 MB GeoTIFF a day, cut and deleted (CHC refuses
    bursts of range requests: HTTP 429). A month lands on the 6th of the next; it is
    downloaded then, so the file grows monthly, and scored each quarter as before.
  - The archive's 2024 file is the template: same cells, variable name, units,
    attributes, encoding. Checked on real days: CHIRTS downloaded = archive, to the bit;
    IMERG Late against the archive's Final on 1-3 Jan 2025: correlation 0.84, as
    expected of two different products.
  - A server that does not answer stops that truth's downloads for the step; the next
    step catches up. Nothing already held is ever rewritten.
- **Training truth stays IMERG Final, the live truth is IMERG Late**, as an agency would
  have it. So Jan-Sep 2025 rain scores differ from the first replay. That difference is
  one of the results, and Late also gives Oct-Dec 2025, which Final never had.
- **Fast clock.** `simulate_operational.py --truth-source online --step --step-days 7`
  moves `ops/clock.json` one simulated week, runs the events due (backfills, biweekly
  rain ticks, quarterly Tmax ticks, January retrains), downloads what is published by
  the new date, and logs a row to `ops/steps.csv`. On wits-cluster the compute nodes
  reach NASA but not UCSB CHC (tested 8 Dec 2026), so `scripts/ops_cluster/
  runner_login.sh` calls it every 5 minutes on the login node (clock and downloads
  only), and each calibration/scoring stage goes to a `batch` node (6 cores, 30 GB)
  through `srun` (`OPS_RUN_PREFIX`). A step that overruns just delays the next; a
  restart carries on from the clock. (`runner.sbatch` is the one-job version for a
  cluster whose nodes reach both providers.)
- **Watching it.** `ssh -t wits-cluster ~/forecastcheck-ops/scripts/ops_cluster/watch.sh`
  shows the simulated date, the next events, the days held per truth, the last scores
  and downloads. `sbatch scripts/ops_cluster/dashboard.sbatch` serves the dashboard on
  a node (`ssh -N -L 8501:<node>:8501 wits-cluster`, then http://localhost:8501); a
  banner on every page gives the simulated date and the truth days downloaded. The dashboard drops its
  caches when the timeline gets a new row, so a page refresh shows the new weeks.

## Go-live: the real-time run on the cluster (decided 10 Dec 2026)

The 2026 replay ran the year with live data (forecasts harmonised from ECMWF open data,
truth downloaded from NASA and UCSB) on a simulated clock. Going live changes only the
clock: it follows the real date. Branch `feat/realtime-verification` (from
`feat/ops-cluster`).

- **Where:** wits-cluster, as the agency's machine. **Models:** IFS, AIFS single and AIFS
  ens, the three an agency downloads with no access of ours (ECMWF open data). GraphCast
  and FGN join once a real-time source with the agency's own access is chosen.
- **Starts from the 2026 replay:** the live run carries on `data_sim_2026` (2025
  backfilled and frozen, 2026 scored as its truth arrived, the stamps). Nothing is redone;
  the replay is the go-live catch-up.
- **The clock:** `simulate_operational.py --live` takes today (UTC) as its end. A clock that
  is behind catches up a week per step, as in the replay; on today, a step re-runs today
  (new runs collected, truth days published since downloaded, events now due run; a done
  event is a no-op through its stamp) and is never "finished".
- **The daily job:** `scripts/ops_cluster/live.sh`, by cron at **10:00 and 14:00 UTC**
  (`crontab.example`). One pass: harmonise the last 7 days' runs not yet in the drop (every
  model at once, one compute node per run; a per-run lock in `harmonize_loop.sh` stops two
  jobs harmonising the same run), step the clock to today, and resubmit the dashboard job
  if it has ended. A pass that finds another running exits; one that finds a step running
  waits for it (up to 8 h). It stops before anything if less than `OPS_MIN_FREE_GB` (50) is
  free.
- **Compute:** each calibration/scoring stage is an `srun` job limited to **8 h** (the
  replay's 3 h was nearly reached by a Tmax tick on 181 days, 2 h 50 min; Q3 and Q4 hold
  273 and 365).
- **How it runs, step by step** (what runs at each pass and event, what it writes, who
  reads it): [docs/realtime.md](docs/realtime.md).
- **Watching it:** `SIM=data_sim_2026 scripts/ops_cluster/watch.sh`, the log
  `data_sim_2026/live.log`, and the dashboard (job `fc-ops-dash26`, port 8511).

## Code changes
**ForecastCheck (`feat/operational`, branched from `feat/tanzania` or from `main` once
PR #16 is merged)**
- A. `scripts/operational.sh`, new: the runner above.
- B. `scripts/run_pipeline.sh`:
  - add `--no-keep-idr`, which deletes each `data/{country}/idr/…/{year}/{model}/{lead}h.nc`
    once the calibrated verification of that variable has run. This alone takes the
    46 GB down to almost nothing.
  - allow the current year when its truth file is partial; it is already allowed, so
    only the message needs saying.
- B2. Training and test windows, expanding (decided):
  - `[Country.windows]` (`train_start`, `min_train_years`) in `config/verification.toml`,
    read through `verification/settings`;
  - `run_pipeline.sh` derives training (2016 … Y-1) and test (Y) from it and from the
    latest final December of each truth (and accepts `--train-years` to override);
  - the yearly retrain, per truth: rescore Y-1 with its final truth, freeze it, refit,
    recompute Y;
  - the minimum-3-years rule, in place of `trainable()`;
  - the window recorded on every score file, plus a window level in the diagnostics path
    (`verification/store.py`);
  - the dashboard opens on the **last 12 months** of scored days (built at read time
    from Y-1 and Y, each day under its own window), with full years and Y to date on
    request, and says which windows the 12 months mix; a threshold curve needs a minimum
    number of events. **Done 8 Dec 2026** (`verification/rolling.py`, the UI readers,
    `month_days` in the summaries); still to do: the minimum-events rule and the window
    label read from the files (the training years are not stored in them yet);
  - the **go-live backfill**: the first run of each truth scores Y-1 with a fit on
    2016 … Y-2 and freezes it. **Done in the replay driver**; to carry into the runner (A);
  - tests for the window arithmetic: in 2026, training 2016-2025 and test 2026; before
    the final December lands, still 2016-2024 / 2025; FGN (2022-2025) calibrated in
    2026; a model with 2 training years scored raw; the 12-month view in February 2027
    spans Mar 2026-Jan 2027 across two windows.
- C. Dashboard picks up new results without a restart:
  - `@st.cache_resource(ttl=3600)` in `ui/services/data_cache.py`;
  - add the file's mtime to the `lru_cache` key in `ui/services/threshold_data.py`.
- D. Docs: a new section "Run it automatically" on `docs/countries/tanzania.md`, conda
  only, covering install of the launchd/cron file, where the logs are, and how to pause
  it.
- E. Tests: the runner's stamp logic (CHIRPS every two weeks, CHIRTS every quarter) and
  the lock; `--no-keep-idr` removes only idr files; the dashboard cache key changes with
  mtime; a saved fit is loaded, not refitted, until the next retrain.
- I. No bucket on the agency side:
  - `run_pipeline.sh`: no DEM copy from the bucket when `data_source` is a local folder
    or the runner is running (`OPS=1`);
  - an agency variant of `deployments/tanzania.toml` with a local `data_source`;
  - the runner refuses a `gs://africlimate-*` source;
  - `docs/countries/tanzania.md`: step 7b is marked as being for our own machines.

**Local_Harmonizer (its own branch and PR)**
- F. (moved to ForecastCheck: `verification/rollup.py`. The Harmonizer keeps its
  layout.)
- G. Commit the Tanzania config that already exists (`config.yaml` block, tests).
  `tanzania_grid.nc` is rebuilt with `scripts/make_reference_grid.py`, not committed if
  it is large.
- H. A `--latest` helper (in `chirps.py`, `imerg.py` and `target_export.py`) that prints,
  **from the upstream files**, the last CHIRPS preliminary day and final month, the last
  IMERG day, and the last complete CHIRTS quarter, for the runner's truth check.
- J. CHC downloaders for CHIRPS (preliminary `fixed/` and final daily files) and
  CHIRTS-ERA5 (daily files), new days only, resumable, into a local folder. A CHIRPS
  `years` that is no longer a fixed list ending in 2025. `chirps.py` builds the current
  year from final days plus preliminary days and records which is which. A NASA GES DISC
  downloader for IMERG daily files (Late or Final, per the decision), with the agency's
  Earthdata account; `imerg.py` reads local files instead of our datalake zarr.
- L. ForecastCheck: rain scores carry a `preliminary` / `final` label, and the dashboard
  shows it (e.g. a "preliminary" tag on the current month's rain).
- O. ForecastCheck, IMERG next to CHIRPS:
  - **done 7 Dec 2026:** the rain forecasts live in `forecast/gridded/precipitation` on
    the grid of the rain truth the machine uses (IMERG's 0.1 deg here), replacing the
    CHIRPS-grid ones. `fetch_country.sh` maps any `raw/<grid>/` folder other than
    `gridded` and `station` (so `raw/imerg/`) into `forecast/gridded/`, and stops if a
    variable is in both, since one folder cannot hold two grids;
  - **done 7 Dec 2026:** rain truth converted by its `units` (IMERG is mm/hr), and
    `imerg` known by name (label "IMERG"); `tests/test_obs_units.py`;
  - **done 7 Dec 2026:** thresholds checked on IMERG 2020 inside Tanzania (7,935 cells):
    >= 1 mm on 32 % of cell-days, >= 60 mm on 0.35 %, so the 1-60 mm/day ladder holds;
    the quick run (2022, days 1 and 3, five models) scores against IMERG end to end;
  - open: scoring CHIRPS and IMERG **on one machine** would need one forecast folder per
    truth grid (for example `forecast/imerg/…` next to `forecast/gridded/…`). An agency
    that keeps CHIRPS picks it in its handover, and gets CHIRPS-grid forecasts;
  - open: a machine holding IMERG-grid forecasts must not also hold `truth/chirps`
    (the grids share no cells). Our bucket still has `target/…/CHIRPS`, so a fetch
    brings it back: remove it there, or have the fetch skip it.
- M. ForecastCheck: **save the fitted IDR** at the yearly retrain (per model, variable and
  lead, under its window), and load it in every run until the next retrain. With the
  expanding window the fit is the same all year, so refitting it on 10 or more growing
  years in every run (about 26 rain and 4 temperature runs a year) would be wasted.
- K. The agency config profile (`config.agency.yaml`): ECMWF open data, the agency's FGN
  and GraphCast sources, and local truth files. Includes a test that it names no
  `gs://africlimate-*` path.

**The simulation (ForecastCheck, its own branch `feat/ops-simulation`)**
- N. `verification/ops/calendar.py`, `verification/ops/state.py`,
  `scripts/simulate_operational.py` and their tests (see "Simulate it here first").


## Steps
0. With the user's OK, free space: delete `data/tanzania/idr` (46 GB, rebuilt by any
   run). **Done 7 Dec 2026:** deleted (51 GB by then); 62 GB free.
0b. Write `scripts/make_handover.sh`, then build and check a Tanzania seed on a drive
    (`shasum -c MANIFEST.sha256`, then `fetch_country.sh --from` on a clean checkout).
0a. **Simulate here first** (see "Simulate it here first"), after step 0:
    1. write change N **on `feat/ops-simulation`**; the tests pass;
    2. `--dry`: check the list of ticks and the retrain dates;
    3. run one tick for real (`--end 2025-01-20`), time it, and estimate the full run
       before starting it;
    4. run the full replay in the background, logs in `data_sim/tanzania/ops/logs/`;
    5. look at it in the dashboard;
    6. **done 8 Dec 2026** ("Result of the replay"). Write up what it showed here: cadence, final replacing preliminary, the retrain
       and the freeze, time and disk per tick.
    7. **done 8 Dec 2026:** the 12-month view and the go-live backfill, built and run on
       the replay (2024 backfilled for both truths).
    8. the live replay on wits-cluster (change P, "The live replay on the cluster"):
       push `feat/ops-cluster`, clone it there, run the handover, set up the conda
       env, run the tests there, then `sbatch scripts/ops_cluster/runner.sbatch` and
       watch it to 20 Jan 2026.
0c. Write `scripts/check_machine.sh` and run it on this Mac, measuring one day per model
    for download volume, time and peak RAM. Put the requirements table in the docs.
1. Release dates of CHIRPS, IMERG and CHIRTS: **done** (see "When CHIRPS, IMERG and
   CHIRTS come out"); decide IMERG Late or Final with the team; copy them into the runner's comments and the docs. Still to measure: how
   many days of past runs ECMWF open data keeps, which is how long a machine can be off
   and still catch up.
2. Harmonizer G, H, J and K, then test the rollup on Tanzania for 2025, comparing it
   with the existing yearly files. Compare CHC's and NASA's 2025 files with our datalake
   zarr, cell by cell.
3. ForecastCheck B, B2, C, I, L, M and O, then A, D and E.
3b. With the agency, at setup: WeatherNext access applied for and its key installed on
    their machine; GraphCast's real-time source chosen; both written into their config
    profile.
4. Dry run: `OPS_DRY=1 ./scripts/operational.sh`, which prints what each stage would do.
5. A real run on this Mac. Then install the launchd file and watch two daily runs, one
   rain run and one temperature run (force the quarterly one by deleting its stamp).
   Run one yearly retrain by hand (training 2016-2025, test 2026) and check that the
   saved fit is reused by the next run.
6. A clean-machine test: install from the flash disk only, with no credentials of ours
   and no `gcloud`, then run one daily, one rain and one temperature cycle.

## Verification
- **Simulation:**
  - the calendar tests pass, and `--dry` lists 26 rain and 4 temperature ticks in 2025;
  - in `timeline.csv`, the visible truth days only grow, and each month's rain switches
    from preliminary to final on its release date;
  - the final 2025 scores match a direct run on the full 2025 truth (training
    2016-2024), to rounding;
  - `idr/` is empty after every tick, and `data/tanzania/diagnostics` is untouched;
  - a second run of a finished simulation does nothing new;
  - the backfill freezes the year before the start under its own window, and the
    dashboard's last 12 months then hold 12 months.
- `python -m pytest tests/` passes in both repos.
- Running the runner twice in a row: the second run does nothing except log "no new
  forecasts, no new truth".
- Deleting a truth's stamp forces one run of that truth only (rain or temperature), and
  `diagnostics/` changes for the current year only.
- When a month's final CHIRPS arrives, that month's rain scores are rebuilt from the
  final and lose the preliminary label; the other months are unchanged.
- After the yearly retrain, last year's scores are frozen under their window, this
  year's are recomputed with the new fit, and later runs load the saved fit.
- After `--no-keep-idr`, `data/tanzania/idr` stays empty, and the dashboard still shows
  the calibrated scores.
- The dashboard, left open, shows new scores within an hour, without a restart.
- When the disk is below `OPS_MIN_FREE_GB`, the runner stops with a clear message before
  writing anything.
- On the clean machine (step 6), installation and all three cycles succeed with no access to
  us. The logs name no `gs://africlimate` path, and the agency profile test passes.

# Live truth downloads: what the met agency sets up

In operation, ForecastCheck scores the forecasts against observations of the **current
year**, which nobody hands over: the runner downloads them from the providers' public
servers as they are published. This page lists everything the agency's machine needs
for that, in order. It takes about 30 minutes, most of it waiting for an account email.

The past years (the archive used for training) are handed over once and are not
downloaded: see the handover in [OPERATIONAL_PLAN.md](../OPERATIONAL_PLAN.md).

The forecasts are downloaded too, by the Harmonizer: which models can be, and from
where, is in [Forecasts: which models can be downloaded](#forecasts-which-models-can-be-downloaded)
at the end of this page.

## What is downloaded, from where

| | Rain | Temperature (daily maximum) |
|---|---|---|
| Product | **IMERG Late** daily, version 07 (`GPM_3IMERGDL.07`) | **CHIRTS-ERA5** daily Tmax |
| Provider | NASA GES DISC | Climate Hazards Center (CHC), UC Santa Barbara |
| Server | `https://gpm1.gesdisc.eosdis.nasa.gov` | `https://data.chc.ucsb.edu` |
| Path | `/data/GPM_L3/GPM_3IMERGDL.07/{YYYY}/{MM}/3B-DAY-L.MS.MRG.3IMERG.{YYYYMMDD}-S000000-E235959.V07?.nc4` | `/experimental/CHIRTS-ERA5/tmax/tifs/daily/{YYYY}/CHIRTS-ERA5.daily_Tmax.{YYYY}.{MM}.{DD}.tif` |
| Account | **yes**: a free NASA Earthdata account (step 1) | **no**: public, no login |
| Published | every day, about **14.5 hours after the day ends** (about 14:30 UTC the next day) | **once a month**, every day of the month together, about the **6th of the next month** (some months the 5th–11th) |
| Downloaded per day | **~60 KB**: only the country's cells are requested (OPeNDAP subset). If the subset service is down, the whole global file (~27 MB) is downloaded and cut | **~26 MB**: the whole global file is downloaded, cut to the country, then deleted. The server refuses partial (range) reads in bursts |
| Per year | ~25 MB through the line, ~10 MB kept | ~9.5 GB through the line, ~60 MB kept |
| Stored as | mm/hr (the day's mean rate), the same file layout as the handed-over archive | °C, the same layout as the archive |

The version letter in the IMERG file name (`V07B`, `V07C` …) changes when NASA reprocesses;
the runner lists the month's folder and takes the newest, so nothing has to be updated.

The runner never downloads a day twice: each truth's year file grows day by day, and a
day already in it is skipped. A day that is not published yet stops the download for
that truth until the next step.

## 1. Create the NASA Earthdata account (IMERG only)

1. Register at **https://urs.earthdata.nasa.gov/users/new**. Use an agency email address
   that will outlive any one person (e.g. a shared verification mailbox); confirm the
   email NASA sends.
2. Sign in, open **Profile → Applications → Authorized Apps**, click **Approve More
   Applications**, search for **NASA GESDISC DATA ARCHIVE** and **Authorize** it.
   Without this step the login works but every IMERG download is refused (the check in
   step 4 says so).

The account is free. NASA may ask you to accept a new user
agreement from time to time: if downloads start failing with a login error, sign in on
the website once.

## 2. Put the login on the machine that runs the downloads

The runner reads the login from the file `~/.netrc` of the user account that runs it.
Nothing else stores it, and it is sent only to NASA's login server.

```bash
printf 'machine urs.earthdata.nasa.gov login YOUR_USER password YOUR_PASSWORD\n' >> ~/.netrc
chmod 600 ~/.netrc          # only this user may read it
```

Or open `~/.netrc` in an editor and add that one line. If the file already has other
`machine` lines, keep them: one line per server.

- Put it on the machine that **downloads**. On a cluster, that is where the runner's
  clock runs (the login node in our wits-cluster setup), not the compute nodes.
- Never commit `.netrc`, paste it into a ticket, or copy it to a shared folder.
- When the password changes on the website, change it here too.

## 3. Open the network

The downloading machine must be able to open outgoing **HTTPS (port 443)** connections to:

| Host | Why |
|---|---|
| `urs.earthdata.nasa.gov` | NASA login (IMERG downloads redirect here once per session) |
| `gpm1.gesdisc.eosdis.nasa.gov` | IMERG Late files |
| `data.chc.ucsb.edu` | CHIRTS-ERA5 files |

No incoming connection is needed. If the site reaches the internet through a proxy, set
it for the user that runs the runner, e.g. in `~/.bashrc`:

```bash
export HTTPS_PROXY=http://proxy.example.org:3128
```

**On a cluster, check every kind of node.** On wits-cluster the compute nodes reach NASA
but not CHC, so the clock and the downloads run on the login node and only the
calibration goes to compute nodes (`scripts/ops_cluster/runner_login.sh`). Step 4 run
on each kind of node shows which can do what.

## 4. Check it

From the repository folder, on the machine (and node) that will download:

```bash
conda activate forecastcheck
python -m verification.ops.check --data data/tanzania
```

It checks the login file, that each server answers, and downloads one real day from
each source, cut to the country's grid exactly as the runner does (into a temporary
folder: nothing is written to `data/`). A working machine prints:

```
1. Earthdata login
  ok    ~/.netrc: Earthdata login for user '…', private file
2. Network
  ok    NASA Earthdata login: HTTP 200
  ok    NASA GES DISC (IMERG): HTTP 200
  ok    UCSB CHC (CHIRTS): HTTP 200
3. One day from each source
  ok    IMERG Late daily V07 (NASA GES DISC): 2026-12-06: 129×132 cells, mean 3.62 mm/day, 0.06 MB downloaded
  ok    CHIRTS-ERA5 daily Tmax (UCSB CHC): 2026-11-01: 258×264 cells, mean 31.00 °C, 26.78 MB downloaded

all checks passed: the runner can download the truths
```

Each `FAIL` line says what to do. `--day 2025-03-10` checks a chosen day instead.

## 5. Start the runner

Once the check passes, the runner does the rest (see `scripts/ops_cluster/`): it downloads
the new days at every step, scores them on the agency's schedule (rain every two weeks,
temperature every quarter) and keeps a log of every day it fetched in
`ops/fetch_log.csv` (date, cells, MB, seconds).

## When a download fails

The runner never stops for a download problem. It keeps the days it has, notes the
problem, and tries again at the next step; once the server answers, the missing days
come down in one go. What you see and what to do:

| Seen in the runner log / dashboard banner | Cause | What to do |
|---|---|---|
| `server unreachable (… ConnectTimeout)` | no network route to that host: firewall, proxy, outage, or the provider is temporarily blocking this machine's address | run step 4; if only this machine fails and others reach the host, ask IT. A block that follows a burst of downloads usually lifts by itself within hours |
| `401` / `403 … check the Earthdata login` | wrong user or password in `~/.netrc`, or the GES DISC application not authorized | sign in at urs.earthdata.nasa.gov; redo steps 1.2 and 2 |
| `not a netCDF file` | NASA answered with a web page (usually its login page) instead of the data | as for 401 |
| `HTTP 429` / `503` | the provider is busy or limiting requests | nothing: the runner slows down and retries next step |
| a truth stops growing for days, no error | the provider has not published (CHIRTS: before the ~6th of the month; IMERG: an outage, see https://disc.gsfc.nasa.gov) | nothing: it resumes when they publish |

A server that does not answer is given 15 seconds and one retry, so an outage costs a
step a few seconds, not the schedule.

## Forecasts: which models can be downloaded

Checked on the providers' servers on 9 December 2026. **IFS, AIFS single and AIFS ens
are open** (no account, a mirror keeps every day) and the Harmonizer already reads them.
FGN needs the agency's own Google access. The GraphCast we trained on is no longer
published anywhere.

| Model | Provider | Where to download | Access | Format and grid | Lead time | Published (00z run) | How far back | In our training |
|---|---|---|---|---|---|---|---|---|
| **IFS** (HRES, deterministic) | ECMWF open data | `https://data.ecmwf.int/forecasts/{YYYYMMDD}/00z/ifs/0p25/oper/`; mirrors: AWS `s3://ecmwf-forecasts` (`https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com`), Google `gs://ecmwf-open-data` | open, no account | GRIB2, 0.25° | 0–360 h (15 days) | ~08:40–09:00 UTC | ECMWF site: last 4 days; AWS: since 18 Jan 2023 | yes: 2018–2022, 2024–2025 |
| **AIFS single** (deterministic) | ECMWF open data | `…/{YYYYMMDD}/00z/aifs-single/0p25/oper/`, same mirrors | open | GRIB2, 0.25° | 0–360 h | ~05:30–07:00 UTC | as IFS | yes: 2016–2025 (~8 runs a month) |
| **AIFS ens** (ensemble) | ECMWF open data | `…/{YYYYMMDD}/00z/aifs-ens/0p25/enfo/`, same mirrors | open | GRIB2, 0.25°, control + members | 0–360 h | ~05:30–07:00 UTC | as IFS | yes: 2016–2023 |
| **IFS ens** (ensemble) | ECMWF open data | `…/{YYYYMMDD}/00z/ifs/0p25/enfo/`, same mirrors | open | GRIB2, 0.25° | 0–360 h | ~08:40–09:00 UTC | as IFS | no hindcast |
| **FGN** (WeatherNext 2) | Google WeatherNext | BigQuery `gcp-public-data-weathernext.weathernext_2_0_0`, Earth Engine, Zarr on GCS (`gs://weathernext/…`) | **gated**: the WeatherNext data request form, with the agency's own Google account | Zarr / BigQuery, 0.25°, 64 members | 15 days | ~06:50 UTC (when last measured) | real-time set since 2025 | yes: 2022–2025 |
| **WeatherNext 3** | Google WeatherNext | BigQuery, Earth Engine (0.05° and 0.1° datasets) | **gated**, same form | 0.05° / 0.1° surface, 0.25° pressure levels | 15 days | hourly initialisations | since Aug 2026 | no: needs a hindcast |
| **AIGFS** (NOAA, GraphCast-based) | NOAA (EAGLE) on AWS | `s3://noaa-nws-graphcastgfs-pds/aigfs.{YYYYMMDD}/` (`https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com`) | open | GRIB2, 0.25°, 6-hourly steps | 0–384 h | daily | since 16 Apr 2026 (this layout) | no: a different model from our GraphCast |

No longer published in real time:

| Model | Was published by | Ended |
|---|---|---|
| **GraphCast** (WeatherNext Graph), the one in our training | Google WeatherNext | deprecated 29 July 2026 |
| GraphCastGFS (NOAA's GraphCast run, from NOAA's own analysis) | NOAA, AWS `graphcastgfs.*` | last run 5 May 2026 |
| GenCast (WeatherNext Gen) | Google WeatherNext | deprecated 29 July 2026 |

What it means for operation:

- **IFS, AIFS single and AIFS ens** run as trained. ECMWF's own site keeps only four
  days, so a machine that was off longer catches up from the AWS or Google mirror.
- **FGN** runs once the agency has its own WeatherNext access. Google keeps WeatherNext 2
  for existing users and recommends WeatherNext 3 for new projects, so plan its successor.
- **GraphCast** has no real-time source. To decide with the team: drop it, replace it
  (WeatherNext 3 or AIGFS, either one with a new hindcast to train the IDR on), or run
  GraphCast in-house from its open weights starting from ECMWF's open IFS analysis (a GPU
  and setup; its starting conditions differ slightly from the runs we trained on).

The publication times were measured on our machines earlier this year; the paths, lead
lengths and archive dates were read on the servers on 9 Dec 2026; the WeatherNext details
come from Google's pages ([WeatherNext 2](https://developers.google.com/weathernext/guides/models-wn2),
[WeatherNext 3](https://developers.google.com/weathernext/guides/models),
[WeatherNext Graph](https://developers.google.com/weathernext/guides/models-wn-graph),
[deprecation](https://developers.google.com/weathernext/guides/deprecation)), and the NOAA
ones from [GribStream](https://gribstream.com/blog/noaa-ai-gfs-aigfs-aigefs-hgefs-operational).

## What could change at the providers

- **IMERG version.** V07 Late is current. When NASA moves to V08, the product name in
  `verification/ops/fetch.py` (`IMERG_DIR`) changes, and the archive must move to the
  same version so training and scoring use one product.
- **CHIRTS-ERA5 is labelled experimental** on CHC's server. If its path changes,
  `CHIRTS_URL` in `verification/ops/fetch.py` is the one line to update.
- Both providers publish their own status: NASA's at https://disc.gsfc.nasa.gov (news
  and outages), CHC's at https://www.chc.ucsb.edu.

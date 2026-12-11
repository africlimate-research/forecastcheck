# Tanzania (TMA)

Tanzania Meteorological Authority. This page takes you from a fresh machine to the
dashboard, step by step, with conda.

## What is verified against what

Five forecast models over TMA's national box (28.3–41.5° E, 12.8° S–0.1° N), on two
grids: **rain on IMERG's own 0.1° grid** (129 × 132 cells, 7,935 in Tanzania) and
**temperature on the 0.05° grid** (258 × 264 cells, 30,817 in Tanzania). Each truth shares
its forecasts' grid exactly, so nothing is regridded at scoring time.

| variable | truth | years |
|---|---|---|
| **Precipitation** (mm/day) | `imerg` — GPM IMERG V07B Final, 0.1° | 2016 – 30 Sep 2025 |
| **Daily maximum temperature** (°C) | `chirts` — CHIRTS-ERA5 | 2016–2025 |

IMERG Final runs about four months behind real time, and V07 Final stops at
30 September 2025, so the 2025 rain scores cover January–September only. The IMERG file
stores rain as mm/hr (its `units` say so); every reader converts it to mm/day, so the
thresholds below stay daily totals.

The study is rain and Tmax.

| model | years | lead days | forecasts a year |
|---|---|---|---|
| `graphcast` — GraphCast | 2016–2025 | 1–9 | every day |
| `ifs` — IFS | 2018–2025, **no 2023** | 1–9; 2024: odd days only | every day |
| `aifs_single` — AIFS, deterministic | 2016–2025 | 1–9 | 91 (~8 a month) |
| `aifs_ens` — AIFS, ensemble mean | 2016–2023 | 1–9 | 91 (~8 a month) |
| `fgn` — FGN | 2022–2025 daily; **2016–2021 partial** (below) | 1–9 | every day (2022–2025) |

The two AIFS are separate forecasts and stay separate on every chart.
Each test year has four or five models: **2022** GraphCast, IFS, both AIFS and FGN;
**2024** and **2025** GraphCast, IFS, AIFS-SINGLE and FGN.

FGN's 2016–2021 hindcasts (added December 2026) are partial: blocks of about seven weeks,
not whole years, and each variable misses some years.

| FGN, 2016–2021 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 |
|---|---|---|---|---|---|---|
| rain: forecast days | 105 | 53 | 104 | — | 87 | — |
| Tmax: forecast days | 105 | 53 | — | — | 87 | 66 |

They are FGN's training years, so FGN is now calibrated like the other models, but on
349 days of rain and 311 of Tmax against ~2,190 for a daily model, unevenly spread over
the seasons: treat its calibrated scores (CRPS, ROC, reliability, cost-loss) as weaker
than the others'. Its raw scores (MAE, bias, correlation) on 2022–2025 are unaffected.

All of it comes from one place, TMA's folder in the africlimate verification bucket:
`gs://africlimate-verification/TMA-local-engine`.

---

## Step by step (conda)

Works on Linux and macOS (on Windows, inside WSL: see step 1). From step 2 on, run every
command from the repository folder.

### 1. Install conda (once per machine)

Already have conda (Miniforge, Miniconda or Anaconda)? `conda --version` prints a
version: go to step 2. Otherwise install [Miniforge](https://github.com/conda-forge/miniforge),
the same way on macOS (Apple silicon or Intel) and Linux (x86-64 or arm64). In a terminal:

```bash
cd ~
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash "Miniforge3-$(uname)-$(uname -m).sh"
```

The installer asks three things:

1. **The licence**: press `Enter` to page through it (or `q` to skip to the end), then
   type `yes`.
2. **Where to install**: press `Enter` to keep `~/miniforge3`.
3. **"Do you wish to update your shell profile to automatically initialize conda?"**:
   type `yes`. Without it the `conda` command is not found.

**Close the terminal and open a new one** (the change only reaches new terminals), then
check it:

```bash
conda --version        # prints e.g. "conda 25.x.x"
```

The prompt now starts with `(base)`. If it says `conda: command not found`, the third
answer was missed: run `~/miniforge3/bin/conda init "$(basename "$SHELL")"`, then close
and reopen the terminal again. On a Mac without `curl` working, `brew install miniforge`
does the same. The installer file can be deleted afterwards:
`rm ~/Miniforge3-*.sh`.

Windows is not supported directly: install WSL with Ubuntu
(`wsl --install` in PowerShell as administrator, then restart), open the Ubuntu terminal,
and follow this page there as on Linux.

### 2. Get the code

```bash
git clone https://github.com/africlimate-research/forecastcheck.git
cd forecastcheck
```

Already have it? Bring it up to date instead: `git checkout main && git pull`.

### 3. Create the environment (once, a few minutes)

```bash
conda env create -f environment.yml
conda activate forecastcheck
```

`conda activate forecastcheck` is needed in **every new terminal** before the commands
below. The environment already holds the Google Cloud CLI (`gcloud`) the fetch uses.

After a `git pull` that changed `environment.yml`, update it:
`conda env update -f environment.yml --prune`.

### 4. Check the installation

```bash
python -m pytest tests/          # needs no data; ends with "passed"
```

### 5. Choose Tanzania (once per machine)

```bash
echo tanzania > .deployment
```

Every command and the dashboard now run as Tanzania. `.deployment` is not in git, so
`git pull` never changes it.

### 6. Give access to the bucket

The bucket is private. Either point at a Google Cloud key **by its path** — never copy
the key into the repository:

```bash
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json
```

or sign in as yourself, once: `gcloud auth login`.

Getting the data from a pen drive instead (step 7b)? Skip this step.

### 7. Fetch the data

First a dry run (it lists what it would fetch, and downloads nothing), then for real:

```bash
./scripts/fetch_country.sh --with-aifs --with-fgn
./scripts/fetch_country.sh --with-aifs --with-fgn --apply
```

`--with-aifs` adds the two AIFS models and `--with-fgn` adds FGN; without them you get
GraphCast and IFS only. All five come to about **25 GB** (GraphCast 9.8, IFS 7.0, FGN
3.5, AIFS-ENS 1.3, AIFS-SINGLE 1.2, observations 1.3, the elevation map 0.9 MB): check the
disk has room first (`df -h .`). Rain is the small part (4.2 GB of forecasts, 0.1 GB of
IMERG): the 0.1° grid has a quarter of the 0.05° grid's cells.
Re-running is safe and resumes an interrupted download. It writes to `data/tanzania/`:

```
data/tanzania/forecast/gridded/{precipitation,temperature_max}/{year}/{model}/{lead}h.nc
data/tanzania/truth/imerg/gridded/precipitation/{year}.nc
data/tanzania/truth/chirts/gridded/temperature_max/{year}.nc
data/tanzania/assets/dem.nc
```

The rain forecasts come from the bucket's `raw/imerg/precipitation/` (already on IMERG's
grid) and land in `forecast/gridded/precipitation/` like the others; the fetch refuses a
variable found both there and in `raw/gridded/`, since one folder cannot hold two grids.

Rain is scored against IMERG only. The bucket also holds CHIRPS rain, which the fetch does
not download. A `data/tanzania/truth/chirps/` folder left by an earlier fetch is ignored by
step 8 and can be deleted.

`dem.nc` (elevation, for the altitude bands) is copied last. If it is missing (the fetch
was interrupted, or a pen drive held no `assets/` folder), step 8 fetches it from the
bucket on its own; without bucket access the run goes on, with no altitude bands.

### 7b. Or: copy the data from someone's pen drive

No bucket access, or a slow connection? Someone who has the data can hand it over on a
pen drive (or an external disk, or a shared folder), and step 7 then reads from it
instead of the bucket. Everything else on this page stays the same.

**On your machine:**

1. Plug in the pen drive and find its path:

   ```bash
   ls /Volumes                 # macOS: the drive is /Volumes/<NAME>
   ls /media/$USER             # Linux: the drive is /media/$USER/<NAME>
   ```

2. Check the folder on it is TMA's copy: it must hold `raw/` and `target/` (and
   `assets/`):

   ```bash
   ls /Volumes/<NAME>/TMA-local-engine        # → assets  raw  target
   ```

3. Dry run first (it lists what it would copy), then copy, with the same model options as
   step 7:

   ```bash
   ./scripts/fetch_country.sh --from /Volumes/<NAME>/TMA-local-engine --with-aifs --with-fgn
   ./scripts/fetch_country.sh --from /Volumes/<NAME>/TMA-local-engine --with-aifs --with-fgn --apply
   ```

   It copies into `data/tanzania/` exactly as from the bucket (same folders, same
   renames), counts what arrived against what the drive holds, and ends with
   `done — data is in …`, or says what is missing. An interrupted copy resumes when you
   re-run the same command. The pen drive is only read, never changed. If the drive was
   last written by a Mac, its hidden `._` files are skipped.

Fetching from a pen drive needs no `gcloud` login. The conda environment (step 3) still
needs the internet once, to download its packages.

**Preparing the pen drive** (for the person who has bucket access): formatted exFAT so
both Mac and Linux read it. The data alone takes a 64 GB drive. The ready-made calibration
(step 7c) adds about 100 GB, so either use a 256 GB drive and copy TMA's whole folder, or
copy the data and only the part of the calibration the class will use. Both resume if
interrupted:

```bash
# Everything (data + all ready-made calibration): a 256 GB drive
gcloud storage rsync -r gs://africlimate-verification/TMA-local-engine \
    /Volumes/<NAME>/TMA-local-engine

# Or: the data, then the calibration for 2022 only (a 64 GB drive)
gcloud storage rsync -r --exclude='^precomputed/' \
    gs://africlimate-verification/TMA-local-engine /Volumes/<NAME>/TMA-local-engine
gcloud storage rsync -r --exclude='^(?![^/]+/gridded/[^/]+/2022/)' \
    gs://africlimate-verification/TMA-local-engine/precomputed/idr \
    /Volumes/<NAME>/TMA-local-engine/precomputed/idr
```

### 7c. Ready-made calibration (recommended for a class)

IDR calibration is the slow stage of the pipeline: one lead day of one model's
temperature takes from tens of minutes to hours on a laptop. The calibration files are
therefore computed in advance and kept in the bucket, under `precomputed/idr/`, for lead
days 1, 3, 5, 7 and 9, test years 2022, 2024 and 2025, rain and Tmax, and every model that
can be calibrated (GraphCast, IFS, both AIFS). FGN is not among them: with `--with-fgn`
step 8 calibrates it on the machine (see its partial training years above). Add
`--with-idr` to the fetch
(from the bucket or with `--from` a pen drive), and step 8 uses them instead of computing
them:

```bash
./scripts/fetch_country.sh --with-aifs --with-fgn --with-idr --idr-years 2022 --idr-leads 1,3
./scripts/fetch_country.sh --with-aifs --with-fgn --with-idr --idr-years 2022 --idr-leads 1,3 --apply
```

They are big: up to ~2.5 GB for one model's Tmax at one lead day and test year, less for
rain and for AIFS (a quarter of the forecasts), about 100 GB in all. `--idr-years` and
`--idr-leads` (lead days) take only what the class will use; leave them out to take
everything. Only the models chosen with `--with-aifs` (and GraphCast and IFS) are fetched.
They land where step 8 looks for them, laid out exactly as it writes them:

```
data/tanzania/idr/{imerg,chirts}/gridded/{precipitation,temperature_max}/{year}/{model}/{lead}h.nc
```

### 8. Run the pipeline

```bash
./scripts/run_pipeline.sh                                  # quick: rain and Tmax, 2022, lead days 1 and 3
./scripts/run_pipeline.sh --variable precipitation         # one of them only (or temperature_max)
./scripts/run_pipeline.sh --full                           # rain and Tmax, 2022 and 2024, days 1, 3, 5, 7
./scripts/run_pipeline.sh --full --leads 1,3,5,7,9         # ... and day 9, which Tanzania also has
```

Each run does three stages — raw skill, IDR calibration, calibrated skill — and every
truth on disk is used: IMERG for rainfall, CHIRTS for Tmax. `--year 2025`
tests one more year with the same training. Training follows one rule:
the years 2016–2021, each model on the ones it has. The pipeline runs every model it finds
on disk (all five), and a year or lead a
model lacks is skipped with a note, not an error. A model with no training year on disk is
scored raw and not calibrated, and the run says so. FGN is calibrated on its partial
2016–2021 hindcasts; it has no ready-made calibration (step 7c), so with `--with-fgn` the
run computes its IDR files itself, which adds time. Temperature is the big grid (68,112 cells, 30,817 in Tanzania; rain
has 17,028 and 7,935), so `--full` takes a while: start it, then read the dashboard when
it ends.

**Calibration already on disk is kept.** An IDR file fetched in step 7c (or left by an
earlier run) is used as it is when it was made with the same thresholds and training
years; only the leads that are missing are computed, and the run says which it kept. With
the ready-made files for the years and lead days you ask for, step 8 only scores, which
takes minutes. `--recalibrate` computes every lead again, for instance after changing the
thresholds in `config/verification.toml` (a file made with other thresholds is recomputed
anyway).

The commands each stage runs are in the README ("Running it") — use them to run one stage
by hand.

### 9. Open the dashboard

```bash
streamlit run ui/app.py          # http://localhost:8501
```

Stop it with `Ctrl+C`. Restart it after a pipeline run, so it finds the new files.

### For maintainers: publishing the ready-made calibration

`scripts/precompute_idr.sh` computes the files of step 7c and publishes them to
`gs://africlimate-verification/TMA-local-engine/precomputed/idr/`. It needs the data of
step 7 (all five models) and write access to the bucket. It works one file at a time:
calibrate one model, variable, test year and lead day, upload it, check the bucket holds
the same number of bytes, delete the local copy, go on. So a machine needs only a few GB
free beside the data, and a file already in the bucket is skipped: an interrupted run
resumes where it stopped.

```bash
./scripts/precompute_idr.sh --list                    # what is published, what remains
./scripts/precompute_idr.sh                           # lead days 1,3,5,7,9; 2022, 2024, 2025
./scripts/precompute_idr.sh --leads 1,3 --years 2022  # a part first
```

Training is step 8's (2016–2021, each model on the years it has), so the files are the ones
step 8 would compute. Each upload is logged in `data/tanzania/precompute_idr.log` (file,
bytes, minutes). Re-publish after changing the thresholds, the training years or the
calibration code: delete the bucket's `precomputed/idr/` first, since files already there
are skipped.

---

## Settings

In **`config/verification.toml`** under `[Tanzania.*]`:

| | |
|---|---|
| Rain thresholds | 1, 5, 10 … 60 mm/day (13 rungs) |
| Tmax thresholds | 30, 31, 32, 33, 34, 35 °C |
| Seasons | `ond` Oct–Dec (Vuli) · `ndjfma` Nov–Apr (Msimu) · `mam` Mar–May (Masika) · `jjas` Jun–Sep (cool dry) (plus `yearly`) |
| Altitude bands | 0–500 / 500–1000 / 1000–1500 / >1500 m (18 / 23 / 48 / 11 % of the land cells) |
| Regions | 31 regions and 170 districts (`verification/assets/admin_boundaries/tanzania/`) |

The rungs were checked on 2020 inside Tanzania: rain ≥ 1 mm falls on 32 % of IMERG
cell-days and ≥ 60 mm on 0.35 %; Tmax ≥ 30 °C on 40 % and ≥ 35 °C on 0.6 %.

**Seasons follow TMA's two rainfall regimes.** The north, the north-east and the coast are
bimodal: read `ond` (Vuli) and `mam` (Masika). The centre, west and south are unimodal:
read `ndjfma` (Msimu). `ndjfma` crosses the year: Nov–Dec and Jan–Apr of the same
verification year. `jjas` is dry almost everywhere.

The boundaries are OCHA's COD-AB for Tanzania (2018, Tanzania National Bureau of
Statistics / UN OCHA ROSA, CC BY-IGO): the 170 districts, each carrying its region; the
regions, mainland and Zanzibar, are unions of their districts. Curves are pooled per
district and summed to regions and the country at read time, so regions and seasons need
no extra runs.

## Known limits of this data

Read once before quoting a number.

- **The models do not share an evaluation set.** In 2022: GraphCast, IFS, both AIFS and FGN.
  In 2024: GraphCast, IFS (lead days 1, 3, 5, 7, 9), AIFS-SINGLE and FGN. In 2025:
  GraphCast, IFS, AIFS-SINGLE and FGN. Compare models on the same year.
- **FGN's calibration rests on partial training years** — 349 days of rain and 311 of
  Tmax over 2016–2021, in seven-week blocks (no rain in 2019 or 2021, no Tmax in 2018 or
  2019) — so its CRPS, ROC, reliability and cost-loss curves are less reliable than the
  other models'; its MAE, bias and correlation compare like any other.
- **AIFS rests on ~8 forecasts a month** (91 a year, every month represented), a quarter
  of a daily model's samples, so its scores are noisier — and its calibration trains on
  fewer days: 6 × 91 for each. IFS trains on 2018–2021 only.
- **The elevation map is ETOPO1 bedrock** at 1 arc-minute,
  interpolated to each grid (0.05° for temperature, 0.1° for rain). Kilimanjaro's summit cells read ~5,100 m; the top band
  starts at 1,500 m and holds the Southern Highlands, Kilimanjaro, Meru and the Usambaras.
- **Small districts cannot carry a threshold curve.** 21 of 170 districts have fewer than
  10 cells (median: 104) — the town councils (Musoma, Kigoma, Moshi and Bukoba Urban,
  Tunduma: 2–3 cells each) and Zanzibar's districts; `Mjini` (Zanzibar town) has none.
  Read their region or the national view; the sample box under each chart gives the event
  count. Zanzibar's regions are small too (Mjini Magharibi: 5 cells).
- **The national score includes lake water; districts do not.** The country mask covers
  Tanzania's parts of lakes Victoria, Tanganyika and Nyasa, and IMERG and CHIRTS have
  values there. About 2,000 cells (6.5 % of the country) lie in no district, mostly over
  Victoria and Tanganyika: they count in the national score, through the `unassigned`
  region, but in no region or district.
- **Every daily window here is 00–00 UTC**: IMERG, and each model's rain and
  temperature (TMA's harmonised files say so in their `time_convention`). The dashboard's
  generic note that AIFS rain is offset 6 h from a 06–06 UTC truth day does not apply
  to Tanzania.
- **The test years must come after 2021** (2022, 2024, 2025); CHIRTS runs to the end of
  2025, IMERG to 30 September 2025.
- **Rain scores are 0.1° scores.** IMERG is coarser than CHIRTS (0.05°): one rain cell is
  four temperature cells, so a district holds about a quarter as many rain cells as the
  counts below, which are for the 0.05° grid.

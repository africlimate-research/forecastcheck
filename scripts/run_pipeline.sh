#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# Run the pipeline for this machine's country (the one named in .deployment, or
# VERIFICATION_DEPLOYMENT): raw metrics -> IDR calibration -> calibrated metrics and
# threshold curves. docs/countries/tanzania.md explains each stage; this runs them.
#
# By default it runs a QUICK slice, a few minutes even for a big country, so a class can
# run it and see the dashboard: test year 2022, lead days 1 and 3, and for the Heat track
# daily maximum temperature against CHIRTS only. --full runs everything (a trainer's run,
# up to a few hours): test years 2022 and 2024, lead days 1, 3, 5 and 7, every variable.
#
#   ./scripts/run_pipeline.sh                         quick: 2022, days 1 and 3
#   ./scripts/run_pipeline.sh --year 2024             the same slice, another test year
#   ./scripts/run_pipeline.sh --year 2025 --leads 1,3,5,7
#   ./scripts/run_pipeline.sh --variable temperature_max
#   ./scripts/run_pipeline.sh --full                  everything
#   ./scripts/run_pipeline.sh --recalibrate           recompute IDR files already on disk
#
# Calibration is the slow stage. An IDR file already on disk (fetched ready-made with
# fetch_country.sh --with-idr, or left by an earlier run) is kept when it was made with
# the same thresholds and training years, and only the missing leads are computed.
# --recalibrate computes every lead again.
#
# Training is ONE rule for every model: the years 2016-2021. Each model trains
# on the ones it has data for (IFS starts in 2018, so it trains on 2018-2021); a test year
# must come after them. Every truth on disk is scored: the public one(s), and national
# data added with fetch_country.sh --from, gridded or at gauges.
set -euo pipefail
cd "$(dirname "$0")/.."

TRAIN_YEARS=2016,2017,2018,2019,2020,2021
LAST_TRAIN_YEAR=2021

usage="usage: run_pipeline.sh [--year Y[,Y]] [--leads D[,D]] [--variable V] [--product P] [--full] [--recalibrate]"
YEARS=""; LEADS=""; VARIABLE=""; PRODUCT=""; FULL=0; RECALIBRATE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --year)     YEARS="${2:?--year needs a year, e.g. 2024}"; shift ;;
    --leads)    LEADS="${2:?--leads needs lead days, e.g. 1,3}"; shift ;;
    --variable) VARIABLE="${2:?--variable needs a name, e.g. temperature_max}"; shift ;;
    --product)  PRODUCT="${2:?--product needs a truth, e.g. era5}"; shift ;;
    --full)     FULL=1 ;;
    --recalibrate) RECALIBRATE=1 ;;
    -h|--help)  echo "$usage"; exit 0 ;;
    *)          echo "$usage" >&2; exit 2 ;;
  esac
  shift
done

# The country slug and its data folder, resolved exactly as the pipeline resolves them
# (a misspelt .deployment stops here with the list of countries that exist).
resolved=$(python -c "from verification import config
config.apply_deployment_defaults()
print(config.domain())
print(config.data_root() / config.domain())
print(config.deployment_defaults().get('data_source', ''))")
country=$(sed -n 1p <<< "$resolved")
data=$(sed -n 2p <<< "$resolved")
data_source=$(sed -n 3p <<< "$resolved")

die() { echo "!! $*" >&2; exit 2; }

# The country's study: the variables it verifies (--full runs them all) and what the
# quick slice keeps.
case "$country" in
  tanzania)
    # Rainfall against IMERG and Tmax against CHIRTS, in the quick slice and in --full.
    all_variables="precipitation temperature_max"
    quick_variables="precipitation temperature_max"; quick_product="" ;;   # each its own truth
  africa) die "no country selected: write one to .deployment first, echo tanzania > .deployment" ;;
  *)      die "no pipeline is written for '$country' yet: run the steps from its page in docs/countries/" ;;
esac

if [ "$FULL" = 1 ]; then
  YEARS="${YEARS:-2022,2024}"; LEADS="${LEADS:-1,3,5,7}"
  VARIABLES="${VARIABLE:-$all_variables}"; PRODUCT_FILTER="$PRODUCT"
else
  YEARS="${YEARS:-2022}"; LEADS="${LEADS:-1,3}"
  VARIABLES="${VARIABLE:-$quick_variables}"; PRODUCT_FILTER="${PRODUCT:-$quick_product}"
fi
for v in $VARIABLES; do
  case " $all_variables " in
    *" $v "*) ;;
    *) die "'$v' is not studied for $country (its variables: $all_variables)" ;;
  esac
done
years=(${YEARS//,/ })
for y in "${years[@]}"; do
  [ "$y" -gt "$LAST_TRAIN_YEAR" ] 2>/dev/null \
    || die "test year '$y' must come after the training years (2016-$LAST_TRAIN_YEAR): try 2022, 2024 or 2025"
done
lead_days="${LEADS//,/ }"

# The truth products on disk for one shape (gridded | station), narrowed by --product.
truths() {
  local d name
  for d in "$data"/truth/*/"$1"; do
    [ -d "$d" ] || continue
    name=$(basename "$(dirname "$d")")
    # CHIRPS left by an earlier fetch: rain is scored against IMERG only, and CHIRPS is
    # on another grid than the rain forecasts, so scoring it would stop the run.
    if [ "$name" = chirps ]; then
      echo "note: $d ignored (CHIRPS is not used; rain is scored against IMERG)" >&2
      continue
    fi
    [ -z "$PRODUCT_FILTER" ] || [ "$name" = "$PRODUCT_FILTER" ] || continue
    echo "$name"
  done
  return 0
}

# The models with forecasts on disk for one shape and variable, in a fixed order:
# GraphCast, IFS, AIFS (single and ensemble, from fetch_country.sh --with-aifs), then FGN
# (--with-fgn). Each model is scored on the years it has; a year or lead it lacks is
# skipped with a note, not fatal.
models_on_disk() {   # models_on_disk <shape> <variable>
  local m
  for m in graphcast ifs aifs_single aifs_ens fgn; do
    compgen -G "$data/forecast/$1/$2/*/$m" >/dev/null && echo "$m"
  done
  return 0
}

# Of those, the models with at least one training year on disk: only they can be
# calibrated. FGN's 2016-2021 hindcasts are partial (53-105 forecast days a year), so it
# trains on far fewer days than the daily models; without them it is scored raw only.
trainable() {   # trainable <shape> <variable> <model...>
  local shape=$1 variable=$2 m y; shift 2
  for m in "$@"; do
    for y in ${TRAIN_YEARS//,/ }; do
      if [ -d "$data/forecast/$shape/$variable/$y/$m" ]; then echo "$m"; break; fi
    done
  done
  return 0
}

# Every requested test year must have this truth; say which years it does have if not.
check_years() {   # check_years <product> <shape> <variable>
  local y have
  for y in "${years[@]}"; do
    if [ ! -f "$data/truth/$1/$2/$3/$y.nc" ]; then
      have=$(ls "$data/truth/$1/$2/$3" 2>/dev/null | sed 's/\.nc$//' | paste -sd' ' -)
      die "no $1 truth for $3 in $y ($2). Years on disk: ${have:-none}"
    fi
  done
}

# The elevation file gives the altitude bands. fetch_country.sh copies it last, so an
# interrupted fetch, or a pen drive copied without assets/, leaves it out: fetch it here
# from the country's bucket. Optional: without it the run goes on, with no altitude bands.
if [ ! -f "$data/assets/dem.nc" ]; then
  if [[ "$data_source" == gs://* ]] && command -v gcloud >/dev/null; then
    if [ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" ]; then
      export CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE="${CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE:-$GOOGLE_APPLICATION_CREDENTIALS}"
    fi
    echo "── elevation: no $data/assets/dem.nc, fetching it from $data_source"
    mkdir -p "$data/assets"
    if gcloud storage cp --quiet "$data_source/assets/dem.nc" "$data/assets/dem.nc.part" >/dev/null 2>&1; then
      mv "$data/assets/dem.nc.part" "$data/assets/dem.nc"
    else
      rm -f "$data/assets/dem.nc.part"
      echo "   note: could not fetch it (no access, or none in the bucket): no altitude bands"
    fi
  else
    echo "   note: no $data/assets/dem.nc and no bucket to fetch it from: no altitude bands"
  fi
fi

echo "country: $country | test years: ${years[*]} | lead days: $lead_days | variables: $VARIABLES"
echo "training: 2016-$LAST_TRAIN_YEAR, each model on the years it has (IFS: from 2018)"
skip_flag=(--skip-existing)
if [ "$RECALIBRATE" = 1 ]; then
  skip_flag=()
  echo "calibration: every lead recomputed (--recalibrate)"
elif compgen -G "$data/idr/*/gridded/*/*/*/*h.nc" >/dev/null; then
  echo "calibration: IDR files already on disk are kept; only missing leads are computed"
fi

ran=0
for shape in gridded station; do
  # Gauges need the forecasts read at the gauges too.
  if [ "$shape" = station ] && [ ! -d "$data/forecast/station" ]; then continue; fi
  for product in $(truths "$shape"); do
    for variable in $VARIABLES; do
      [ -d "$data/truth/$product/$shape/$variable" ] || continue
      check_years "$product" "$shape" "$variable"
      models=($(models_on_disk "$shape" "$variable"))
      [ "${#models[@]}" -gt 0 ] || die "no forecasts for $variable ($shape) under $data/forecast (fetch them first)"
      calibrated=($(trainable "$shape" "$variable" "${models[@]}"))
      echo "── $shape, $variable, against $product (models: ${models[*]})"
      for m in "${models[@]}"; do
        case " ${calibrated[*]-} " in *" $m "*) ;;
          *) echo "   note: $m has no training year ($TRAIN_YEARS) on disk: raw scores only, no calibration" ;;
        esac
      done
      if [ "$shape" = gridded ]; then
        station_flag=(); raw_metrics=(mae bias pearsonr spearmanr)
      else
        # A single point has no spatial correlation: gauges get mae and bias only.
        station_flag=(--is-station); raw_metrics=(mae bias)
      fi

      python -m verification.run ${station_flag[@]+"${station_flag[@]}"} \
          --model "${models[@]}" --variable "$variable" --metric "${raw_metrics[@]}" \
          --lead-day $lead_days --year "${years[@]}" --product "$product"

      for model in ${calibrated[@]+"${calibrated[@]}"}; do
        for y in "${years[@]}"; do
          if [ "$shape" = gridded ]; then
            python -m calibration.run --variable "$variable" --model "$model" \
                --leads "$LEADS" --train-years "$TRAIN_YEARS" --test-year "$y" --product "$product" \
                ${skip_flag[@]+"${skip_flag[@]}"}
          else
            python -m calibration.run_station --model "$model" \
                --leads "$LEADS" --train-years "$TRAIN_YEARS" --test-year "$y" --product "$product"
          fi
        done
      done

      if [ "${#calibrated[@]}" -gt 0 ]; then
        python -m verification.run ${station_flag[@]+"${station_flag[@]}"} \
            --model "${calibrated[@]/%/-idr}" --variable "$variable" \
            --metric crps roc reliability cost_loss \
            --lead-day $lead_days --year "${years[@]}" --product "$product"
      fi
      ran=$((ran + 1))
    done
  done
done

[ "$ran" -gt 0 ] || die "nothing to run: no ${PRODUCT_FILTER:-truth} data for $VARIABLES under $data/truth (fetch it first)"
echo "done — restart the dashboard to see the new results"

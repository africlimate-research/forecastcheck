#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# For maintainers: compute the IDR calibration files in advance and publish them to the
# country's bucket, so a training class fetches them (fetch_country.sh --with-idr) and
# run_pipeline.sh skips the slow calibration stage.
#
# One file at a time: calibrate one (lead, test year, variable, model), upload it to
#   {data_source}/precomputed/idr/{product}/gridded/{variable}/{year}/{model}/{lead}h.nc
# (the same layout as data/{country}/idr/), check the bucket holds the same number of
# bytes, then delete the local copy. A machine therefore never holds more than one file
# (up to ~2.5 GB for temperature) beside the input data. A file already in the bucket
# is skipped, so an interrupted run resumes where it stopped.
#
# Training is run_pipeline.sh's: the years 2016-2021, each model on the ones it has.
# Lead days go outermost, so the short leads are published first.
#
# Usage:  ./scripts/precompute_idr.sh --list                 # what is done, what remains
#         ./scripts/precompute_idr.sh                        # compute, upload, delete
#         ./scripts/precompute_idr.sh --leads 1,3 --years 2022
#         ./scripts/precompute_idr.sh --keep                 # keep the local copies too
#
# Defaults: lead days 1,3,5,7,9; test years 2022,2024,2025; rain and Tmax; GraphCast,
# IFS and both AIFS. FGN is left out (pass --models fgn to add it): its 2016-2021
# hindcasts are partial, so a run calibrates it locally when it is on disk. Needs gcloud with
# write access to the bucket (GOOGLE_APPLICATION_CREDENTIALS or gcloud auth login).
set -euo pipefail
cd "$(dirname "$0")/.."

TRAIN_YEARS=2016,2017,2018,2019,2020,2021
LEADS=1,3,5,7,9
YEARS=2022,2024,2025
VARIABLES=precipitation,temperature_max
MODELS=graphcast,ifs,aifs_single,aifs_ens
LIST=0; KEEP=0; DEST=""

usage="usage: precompute_idr.sh [--list] [--keep] [--leads D,D] [--years Y,Y] [--variables V,V] [--models M,M] [--dest gs://…/precomputed/idr]"
while [ $# -gt 0 ]; do
  case "$1" in
    --list)      LIST=1 ;;
    --keep)      KEEP=1 ;;
    --leads)     LEADS="${2:?}"; shift ;;
    --years)     YEARS="${2:?}"; shift ;;
    --variables) VARIABLES="${2:?}"; shift ;;
    --models)    MODELS="${2:?}"; shift ;;
    --dest)      DEST="${2:?}"; shift ;;
    -h|--help)   echo "$usage"; exit 0 ;;
    *)           echo "$usage" >&2; exit 2 ;;
  esac
  shift
done

resolved=$(python -c "from verification import config
config.apply_deployment_defaults()
print(config.data_root() / config.domain())
print(config.deployment_defaults().get('data_source', ''))")
data=$(sed -n 1p <<< "$resolved")
source_=$(sed -n 2p <<< "$resolved")
DEST="${DEST:-$source_/precomputed/idr}"
[[ "$DEST" == gs://* ]] || { echo "!! no bucket to publish to (pass --dest gs://…)" >&2; exit 2; }

gcloud() { PYTHONWARNINGS=ignore::FutureWarning command gcloud "$@"; }
type -P gcloud >/dev/null || { echo "!! needs the Google Cloud CLI (gcloud)" >&2; exit 1; }
if [ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" ]; then
  export CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE="${CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE:-$GOOGLE_APPLICATION_CREDENTIALS}"
fi
export CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_THRESHOLD="${CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_THRESHOLD:-0}"
# Upload every file whole. A file gcloud uploads in parallel pieces becomes a
# "composite object", which has no MD5: fetch_country.sh downloads whole files checked
# by MD5, and a machine without the google-crc32c library would then skip the file.
export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False

# Access first: an empty listing below must mean "nothing published yet", never "could
# not read the bucket" (that would recompute everything, then fail at the upload).
gcloud storage ls "${DEST%/precomputed/idr}/" >/dev/null || {
  echo "!! cannot read ${DEST%/precomputed/idr} — GOOGLE_APPLICATION_CREDENTIALS or gcloud auth login" >&2
  exit 1; }
# What the bucket already holds, listed once: {relative path} {bytes}.
in_bucket=$(gcloud storage ls -l "$DEST/**" 2>/dev/null \
            | awk -v d="$DEST/" '$NF ~ /\.nc$/ {p=$NF; sub(d, "", p); print p, $1}' || true)
bucket_size() { awk -v p="$1" '$1 == p {print $2}' <<< "$in_bucket"; }

# The truth each variable is scored against: the one on disk (CHIRPS is not used).
product_for() {
  local d name
  for d in "$data"/truth/*/gridded/"$1"; do
    [ -d "$d" ] || continue
    name=$(basename "$(dirname "$(dirname "$d")")")
    [ "$name" = chirps ] && continue
    echo "$name"; return 0
  done
}

has_training() {   # has_training <variable> <model>
  local y
  for y in ${TRAIN_YEARS//,/ }; do
    [ -d "$data/forecast/gridded/$1/$y/$2" ] && return 0
  done
  return 1
}

log="$data/precompute_idr.log"
mkdir -p "$data"
done_n=0; todo_n=0; skip_n=0; made_n=0
echo "into: $DEST | lead days: $LEADS | test years: $YEARS"
for d in ${LEADS//,/ }; do
  h=$((d * 24))
  for y in ${YEARS//,/ }; do
    for v in ${VARIABLES//,/ }; do
      product=$(product_for "$v")
      [ -n "$product" ] || { echo "!! no truth for $v under $data/truth" >&2; exit 1; }
      for m in ${MODELS//,/ }; do
        rel="$product/gridded/$v/$y/$m/${h}h.nc"
        if [ ! -f "$data/forecast/gridded/$v/$y/$m/${h}h.nc" ] || ! has_training "$v" "$m"; then
          skip_n=$((skip_n + 1)); continue          # this model has no such forecast
        fi
        if [ -n "$(bucket_size "$rel")" ]; then
          done_n=$((done_n + 1)); [ "$LIST" = 1 ] && echo "  done   $rel ($(bucket_size "$rel") bytes)"
          continue
        fi
        todo_n=$((todo_n + 1))
        if [ "$LIST" = 1 ]; then echo "  to do  $rel"; continue; fi

        echo "── $rel"
        start=$(date +%s)
        python -m calibration.run --variable "$v" --model "$m" --leads "$d" \
            --train-years "$TRAIN_YEARS" --test-year "$y" --product "$product" --skip-existing
        local_file="$data/idr/$rel"
        if [ ! -f "$local_file" ]; then
          echo "   note: nothing written for $rel (no test days at this lead): skipped"
          continue
        fi
        size=$(wc -c < "$local_file" | tr -d ' ')
        md5=$(openssl md5 -binary "$local_file" | base64)
        gcloud storage cp --quiet "$local_file" "$DEST/$rel"
        got=$(gcloud storage objects describe "$DEST/$rel" --format='value(size,md5_hash)' \
              | tr '\t' ' ')
        if [ "$got" != "$size $md5" ]; then
          echo "!! $DEST/$rel holds '${got:-nothing}', not '$size $md5' (bytes, MD5):" >&2
          echo "   local copy kept, stopping" >&2
          exit 1
        fi
        mins=$(( ($(date +%s) - start) / 60 ))
        printf '%s,%s,%s,%s\n' "$(date -u +%FT%TZ)" "$rel" "$size" "$mins" >> "$log"
        echo "   uploaded ($((size / 1048576)) MB, $mins min)"
        [ "$KEEP" = 1 ] || rm -f "$local_file"
        made_n=$((made_n + 1))
      done
    done
  done
done

if [ "$LIST" = 1 ]; then
  echo "in the bucket: $done_n | to do: $todo_n | not applicable (no forecast or no training year): $skip_n"
else
  echo "done — $made_n file(s) published this run, $done_n already there (log: $log)"
fi

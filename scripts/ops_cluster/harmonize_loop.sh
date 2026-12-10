#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# The agency's daily forecast job, for the 2026 replay: the Harmonizer (Local_Harmonizer,
# its own checkout and env, unchanged) harmonises each 00z run from START to END, in
# date order, and drops the files in DROP. ForecastCheck never calls it: each replay
# step collects the runs finished up to its simulated date (--forecast-drop DROP).
#
# One loop per model and shard: shard K of N takes every N-th day, so several loops of
# one model run side by side. Each run is one srun job on a compute node (the nodes
# reach ECMWF's open data); a finished run leaves DROP/.published/MODEL/YYYY-MM-DD, so
# a rerun skips it and only failed days are tried again, on the next pass.
#
#   cd ~/forecastcheck-ops
#   nohup scripts/ops_cluster/harmonize_loop.sh ifs 0 3 > harmonised/ifs_0.log 2>&1 &
#
# Measured on a batch node, one Tanzania run, rain + Tmax: AIFS single 1 min (0.5 GB),
# IFS ens 5.2 min (3.3 GB peak).
set -uo pipefail
MODEL=${1:?model: ifs, aifs_single or aifs_ens}
K=${2:-0}
N=${3:-1}
HARMONIZER=${HARMONIZER:-$HOME/Local_Harmonizer}
DROP=${DROP:-$HOME/forecastcheck-ops/harmonised}
START=${START:-2026-01-01}
END=${END:-$(date -u +%F)}
PASSES=${PASSES:-5}
SRUN=${SRUN:-"srun -p batch -N 1 -n 1 -c 4 --mem=16G -t 1:00:00 --job-name=lh-$MODEL"}

cd "$HARMONIZER" || exit 1
mkdir -p "$DROP/.published/$MODEL"
echo "$(date -u +%FT%TZ) $MODEL shard $K/$N, $START -> $END, harmonizer" \
     "$(git rev-parse --abbrev-ref HEAD)@$(git rev-parse --short HEAD), drop $DROP"

days=()
d=$START; i=0
while [[ ! "$d" > "$END" ]]; do
  (( i % N == K )) && days+=("$d")
  d=$(date -u -d "$d + 1 day" +%F); i=$((i + 1))
done

for pass in $(seq 1 "$PASSES"); do
  todo=0
  for d in "${days[@]}"; do
    [[ -e "$DROP/.published/$MODEL/$d" ]] && continue
    # One harmoniser per run: the live job (live.sh) and a catch-up loop may both reach
    # the same day. mkdir is atomic; a lock older than 2 h is a crashed run's, retaken.
    lockd="$DROP/.published/$MODEL.$d.lock"
    if ! mkdir "$lockd" 2>/dev/null; then
      if [[ -n $(find "$lockd" -maxdepth 0 -mmin +120 2>/dev/null) ]]; then
        rmdir "$lockd" 2>/dev/null; mkdir "$lockd" 2>/dev/null || continue
      else
        continue
      fi
    fi
    todo=$((todo + 1))
    t0=$(date +%s)
    # Written to a folder on the node first, then copied into DROP: several nodes
    # creating folders in the shared DROP at once failed one run in three with
    # FileExistsError (the shared file system's directory cache across nodes).
    $SRUN bash -c 'set -e
      out=$(mktemp -d "${TMPDIR:-/tmp}/lh.XXXXXX"); trap "rm -rf $out" EXIT
      env/bin/python -u forecast.py --model "$1" --init-date "$2" --country tanzania \
          --variable precipitation --variable temperature_max --local-out "$out"
      cp -r "$out"/. "$3"/' _ "$MODEL" "$d" "$DROP" > "$DROP/.published/$MODEL.$d.log" 2>&1
    rc=$?
    if [[ $rc -eq 0 ]]; then
      touch "$DROP/.published/$MODEL/$d"
      rm -f "$DROP/.published/$MODEL.$d.log"
      echo "$(date -u +%FT%TZ) $MODEL $d done ($(( $(date +%s) - t0 )) s)"
    else
      echo "$(date -u +%FT%TZ) $MODEL $d FAILED (exit $rc, see $DROP/.published/$MODEL.$d.log)"
    fi
    rmdir "$lockd" 2>/dev/null
  done
  [[ $todo -eq 0 ]] && break
done
left=0
for d in "${days[@]}"; do [[ -e "$DROP/.published/$MODEL/$d" ]] || left=$((left + 1)); done
echo "$(date -u +%FT%TZ) $MODEL shard $K/$N finished: $left of ${#days[@]} days not harmonised"

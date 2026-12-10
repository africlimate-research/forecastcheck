#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# The real-time run on wits-cluster (go-live): what an agency's machine does every day,
# with today's date, today's forecasts and the truth published by today. It carries on
# the 2026 replay's folder (data_sim_2026): 2025 backfilled and frozen, 2026 scored as
# its truth arrived, the stamps saying what is done. Called by cron at 10:00 and 14:00
# UTC (every model is published upstream by ~09:00; 14:00 is the retry):
#
#   0 10,14 * * * $HOME/forecastcheck-ops/scripts/ops_cluster/live.sh >> $HOME/forecastcheck-ops/data_sim_2026/live.log 2>&1
#
# One pass:
#   1. forecasts: harmonise the runs of the last LOOKBACK days that are not in the drop
#      yet, every model side by side (harmonize_loop.sh; each run on a compute node);
#   2. the clock: if it is behind today, step a week at a time until it is on today
#      (the catch-up, as in the replay); then one step on today, which collects the new
#      runs, downloads the truth days published since, and runs what has become due
#      (rain every other Monday, Tmax when a CHIRTS quarter lands, the January retrains);
#   3. the dashboard: resubmitted if its job has ended.
# A pass that finds another still running exits at once (flock). Safe to call by hand.
#
#   scripts/ops_cluster/live.sh                 # one pass now
#   tail -f data_sim_2026/live.log              # what it did
#   SIM=data_sim_2026 scripts/ops_cluster/watch.sh
set -uo pipefail
REPO=${REPO:-$HOME/forecastcheck-ops}
PY=${PY:-$HOME/miniforge3/envs/forecastcheck/bin/python}
SIM=${SIM:-data_sim_2026}
SOURCE=${SOURCE:-data_2026}
MODELS=${MODELS:-ifs,aifs_single,aifs_ens}
START=${START:-2026-01-01}
DROP=${DROP:-$REPO/harmonised}
LOOKBACK=${LOOKBACK:-7}            # days of runs re-checked each pass (upstream keeps a few)
STEP_DAYS=${STEP_DAYS:-7}
LEADS=${LEADS:-1,2,3,4,5,6,7,8,9}
CPUS=${CPUS:-6}
MIN_FREE_GB=${OPS_MIN_FREE_GB:-50}
DASH_NAME=${DASH_NAME:-fc-ops-dash26}
DASH_PORT=${DASH_PORT:-8511}
# A Tmax calibration of a model's three lead days on 270+ days runs past 3 h on a batch
# node (2 h 50 min measured on 181 days): 8 h leaves room for a full year.
export OPS_RUN_PREFIX=${OPS_RUN_PREFIX:-"srun -p batch -N 1 -n 1 -c $CPUS -t 8:00:00 --job-name=fc-ops-score"}
export OPS_PARALLEL_MODELS=${OPS_PARALLEL_MODELS:-1}
export OPS_LEAD_GROUPS=${OPS_LEAD_GROUPS:-3}

cd "$REPO" || exit 1
ROOT=$REPO/$SIM
OPS=$ROOT/tanzania/ops
mkdir -p "$OPS"
exec 9> "$OPS/live.lock"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) another live pass is still running: skipped"
  exit 0
fi
log() { echo "$(date -u +%FT%TZ) $*"; }
today=$(date -u +%F)
log "live pass for $today on $(hostname), repo $(git rev-parse --abbrev-ref HEAD)@$(git rev-parse --short HEAD);" \
    "models $MODELS, data $SOURCE -> $SIM, drop $DROP"

free_gb=$(df -Pk "$ROOT" | awk 'NR==2 {print int($4 / 1048576)}')
if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
  log "!! only $free_gb GB free under $ROOT (minimum $MIN_FREE_GB): nothing run"
  exit 1
fi

# 1. Forecasts: the last LOOKBACK days, every model at once; each run is skipped if done.
from=$(date -u -d "$today - $LOOKBACK days" +%F)
pids=()
for m in ${MODELS//,/ }; do
  START="$from" END="$today" PASSES=2 DROP="$DROP" \
    scripts/ops_cluster/harmonize_loop.sh "$m" 0 1 >> "$DROP/${m}_live.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
for m in ${MODELS//,/ }; do
  log "forecasts $m: $(tail -n 1 "$DROP/${m}_live.log" | cut -c22-)"
done

# 2. The clock: catch up a week at a time, then today.
step() {
  "$PY" scripts/simulate_operational.py --live --truth-source online --step \
      --step-days "$STEP_DAYS" --start "$START" \
      --root "$ROOT" --source "$REPO/$SOURCE" --n-jobs "$CPUS" --leads "$LEADS" \
      --models "$MODELS" --forecast-drop "$DROP"
}
clock() { "$PY" -c "import json; print(json.load(open('$OPS/clock.json')).get('clock') or '')" 2>/dev/null; }
# A step still running (the replay's last one, or a long Tmax tick of an earlier pass
# started by hand) holds step.lock: wait for it, up to 8 h, rather than skip the pass.
if ! flock -w 28800 "$OPS/step.lock" true; then
  log "!! a step has held step.lock for 8 h: nothing run (see $OPS/logs/)"
  exit 1
fi
rc=0
while :; do
  before=$(clock)
  step || { rc=$?; log "!! step failed (exit $rc): the next pass retries"; break; }
  after=$(clock)
  [ "$after" = "$today" ] && break                 # on today: done for this pass
  if [ "$after" = "$before" ]; then                # no progress (busy or stuck)
    log "clock did not move ($after): the next pass retries"; break
  fi
done
log "clock at $(clock)"

# 3. The dashboard, kept up: resubmitted when its job has ended.
if ! squeue -h -u "$USER" -n "$DASH_NAME" -o %i | grep -q .; then
  sbatch --job-name="$DASH_NAME" --export=ALL,SIM="$SIM",PORT="$DASH_PORT" \
    scripts/ops_cluster/dashboard.sbatch | sed "s/^/$(date -u +%FT%TZ) dashboard: /"
fi
exit "$rc"

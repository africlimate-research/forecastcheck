#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# The live replay as run on wits-cluster (change P). Its compute nodes reach NASA but
# not UCSB CHC, so the clock and the downloads run here, on the login node (light: a
# few MB a step), and every calibration/scoring stage is sent to a `batch` compute node
# with srun (OPS_RUN_PREFIX). One simulated week every 5 minutes.
#
#   cd ~/forecastcheck-ops
#   nohup scripts/ops_cluster/runner_login.sh > data_sim/runner.log 2>&1 &
#   STEP_SECONDS=120 nohup scripts/ops_cluster/runner_login.sh ... # faster clock
#   pkill -f runner_login.sh                                     # stop; rerun resumes
#
# The dashboard runs as its own small job: sbatch scripts/ops_cluster/dashboard.sbatch
set -euo pipefail
REPO=${REPO:-$HOME/forecastcheck-ops}
PY=${PY:-$HOME/miniforge3/envs/forecastcheck/bin/python}
STEP_SECONDS=${STEP_SECONDS:-300}
STEP_DAYS=${STEP_DAYS:-7}
START=${START:-2025-01-01}
END=${END:-2026-01-20}
CPUS=${CPUS:-6}
export OPS_RUN_PREFIX=${OPS_RUN_PREFIX:-"srun -p batch -N 1 -n 1 -c $CPUS -t 3:00:00 --job-name=fc-ops-score"}
# GraphCast and IFS calibrate at the same time, each on its own compute node.
export OPS_PARALLEL_MODELS=${OPS_PARALLEL_MODELS:-1}
ROOT=$REPO/data_sim
cd "$REPO"
mkdir -p "$ROOT"
echo "$(date -u +%FT%TZ) runner on $(hostname), repo $(git rev-parse --short HEAD); " \
     "$STEP_DAYS days every $STEP_SECONDS s, $START -> $END; stages: $OPS_RUN_PREFIX"
while true; do
  "$PY" scripts/simulate_operational.py --truth-source online --step \
        --step-days "$STEP_DAYS" --start "$START" --end "$END" \
        --root "$ROOT" --source "$REPO/data" --n-jobs "$CPUS" \
    || echo "$(date -u +%FT%TZ) step failed (see above); retried at the next boundary"
  if "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$ROOT/tanzania/ops/clock.json')).get('finished') else 1)" 2>/dev/null; then
    echo "$(date -u +%FT%TZ) clock reached $END: done"
    break
  fi
  now=$(date +%s)
  sleep $(( STEP_SECONDS - now % STEP_SECONDS ))
done

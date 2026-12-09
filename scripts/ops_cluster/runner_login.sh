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
# The 2026 replay: forecasts too come online, from the Harmonizer's drop (see
# harmonize_loop.sh), and the run has its own folders:
#   SIM=data_sim_2026 SOURCE=data_2026 MODELS=ifs,aifs_single,aifs_ens \
#     START=2026-01-01 END=2026-12-08 DROP=$HOME/forecastcheck-ops/harmonised \
#     nohup scripts/ops_cluster/runner_login.sh > data_sim_2026/runner.log 2>&1 &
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
# Lead days 1-9 (every lead GraphCast and IFS have). Each model's lead days are split
# into OPS_LEAD_GROUPS runs, and every (model, run) calibrates at the same time on its own
# compute node: 2 models x 3 groups = 6 jobs, which stays inside the per-user job limit.
LEADS=${LEADS:-1,2,3,4,5,6,7,8,9}
export OPS_PARALLEL_MODELS=${OPS_PARALLEL_MODELS:-1}
export OPS_LEAD_GROUPS=${OPS_LEAD_GROUPS:-3}
MODELS=${MODELS:-graphcast,ifs}
ROOT=$REPO/${SIM:-data_sim}
SOURCE=$REPO/${SOURCE:-data}
DROP=${DROP:-}
cd "$REPO"
mkdir -p "$ROOT"
echo "$(date -u +%FT%TZ) runner on $(hostname), repo $(git rev-parse --short HEAD); " \
     "$STEP_DAYS days every $STEP_SECONDS s, $START -> $END; lead days $LEADS" \
     "in $OPS_LEAD_GROUPS groups; models $MODELS; data $SOURCE -> $ROOT;" \
     "forecasts ${DROP:-handed over}; stages: $OPS_RUN_PREFIX"
while true; do
  "$PY" scripts/simulate_operational.py --truth-source online --step \
        --step-days "$STEP_DAYS" --start "$START" --end "$END" \
        --root "$ROOT" --source "$SOURCE" --n-jobs "$CPUS" --leads "$LEADS" \
        --models "$MODELS" ${DROP:+--forecast-drop "$DROP"} \
    || echo "$(date -u +%FT%TZ) step failed (see above); retried at the next boundary"
  if "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$ROOT/tanzania/ops/clock.json')).get('finished') else 1)" 2>/dev/null; then
    echo "$(date -u +%FT%TZ) clock reached $END: done"
    break
  fi
  now=$(date +%s)
  sleep $(( STEP_SECONDS - now % STEP_SECONDS ))
done

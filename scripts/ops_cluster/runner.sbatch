#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# The live replay on a cluster whose compute nodes reach NASA and UCSB (change P). On
# wits-cluster they do not reach UCSB: use runner_login.sh there. One Slurm job holds one node and runs the
# operational clock fast, one simulated week every 5 minutes, with the test year's truth
# downloaded from NASA (IMERG Late) and UCSB (CHIRTS-ERA5) as each day is published on
# the simulated date. Also serves the dashboard on the node, for an ssh tunnel.
#
#   sbatch scripts/ops_cluster/runner.sbatch          # from the repo on the cluster
#   STEP_SECONDS=120 sbatch scripts/ops_cluster/runner.sbatch   # faster clock
#
# One job for the whole run, not one per tick: the queue (and the per-user job limit)
# would otherwise decide the cadence. Resubmitting continues where the clock stopped
# (data_sim/tanzania/ops/clock.json); a step that overruns 5 minutes just pushes the next
# one to the following 5-minute boundary. Watch it: scripts/ops_cluster/watch.sh
#
#SBATCH --job-name=fc-ops-live
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --time=23:50:00
#SBATCH --output=%x-%j.log
set -euo pipefail

REPO=${REPO:-$HOME/forecastcheck-ops}
PY=${PY:-$HOME/miniforge3/envs/forecastcheck/bin/python}
STEP_SECONDS=${STEP_SECONDS:-300}
STEP_DAYS=${STEP_DAYS:-7}
START=${START:-2025-01-01}
END=${END:-2026-01-20}
PORT=${PORT:-8501}
ROOT=$REPO/data_sim
cd "$REPO"
mkdir -p "$ROOT"

echo "node $(hostname)  repo $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"
echo "clock: $STEP_DAYS simulated days every $STEP_SECONDS s, $START -> $END"

# The dashboard, reading the sandbox. Tunnel from your machine:
#   ssh -N -L $PORT:$(hostname):$PORT wits-cluster   then open http://localhost:$PORT
VERIFICATION_DATA_ROOT=$ROOT VERIFICATION_COUNTRY=Tanzania \
  "$PY" -m streamlit run ui/app.py --server.port "$PORT" --server.address 0.0.0.0 \
  --server.headless true > "$ROOT/dashboard.log" 2>&1 &
DASH=$!
trap 'kill $DASH 2>/dev/null || true' EXIT
echo "$(hostname) $PORT" > "$ROOT/dashboard.where"

while true; do
  "$PY" scripts/simulate_operational.py --truth-source online --step \
        --step-days "$STEP_DAYS" --start "$START" --end "$END" \
        --root "$ROOT" --source "$REPO/data" --n-jobs "${SLURM_CPUS_PER_TASK:-6}"
  if "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$ROOT/tanzania/ops/clock.json')).get('finished') else 1)"; then
    echo "clock reached $END: done. The dashboard stays up for 2 hours."
    sleep 7200
    break
  fi
  now=$(date +%s)
  sleep $(( STEP_SECONDS - now % STEP_SECONDS ))      # start on the next boundary
done

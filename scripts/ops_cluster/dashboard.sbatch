#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# The dashboard of the live replay, on a compute node (change P):
#   sbatch scripts/ops_cluster/dashboard.sbatch
# then on your own machine (the node is written to data_sim/dashboard.where):
#   ssh -N -L 8501:<node>:8501 wits-cluster      and open http://localhost:8501
# The 2026 replay's dashboard, beside it:
#   sbatch --export=ALL,SIM=data_sim_2026 scripts/ops_cluster/dashboard.sbatch
#SBATCH --job-name=fc-ops-dash
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --time=23:50:00
#SBATCH --output=%x-%j.log
set -euo pipefail
REPO=${REPO:-$HOME/forecastcheck-ops}
PY=${PY:-$HOME/miniforge3/envs/forecastcheck/bin/python}
PORT=${PORT:-8501}
SIM=${SIM:-data_sim}
cd "$REPO"
mkdir -p "$SIM"
echo "$(hostname) $PORT" > "$SIM/dashboard.where"
echo "tunnel: ssh -N -L $PORT:$(hostname):$PORT wits-cluster  ->  http://localhost:$PORT"
VERIFICATION_DATA_ROOT=$REPO/$SIM VERIFICATION_COUNTRY=Tanzania \
  exec "$PY" -m streamlit run ui/app.py --server.port "$PORT" --server.address 0.0.0.0 \
  --server.headless true

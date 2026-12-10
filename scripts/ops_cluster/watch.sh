#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# Watch the live replay (change P) from a terminal on the cluster:
#   ~/forecastcheck-ops/scripts/ops_cluster/watch.sh          # refreshes every 30 s
#   ~/forecastcheck-ops/scripts/ops_cluster/watch.sh --once
# From your own machine:  ssh -t wits-cluster ~/forecastcheck-ops/scripts/ops_cluster/watch.sh
set -uo pipefail
REPO=${REPO:-$HOME/forecastcheck-ops}
SIM=${SIM:-data_sim}                 # SIM=data_sim_2026: the 2026 / live run
OPS=$REPO/$SIM/tanzania/ops
PY=${PY:-$HOME/miniforge3/envs/forecastcheck/bin/python}

show() {
  clear
  echo "ForecastCheck live replay — $(date -u '+%Y-%m-%d %H:%M UTC')"
  echo
  if [ ! -f "$OPS/clock.json" ]; then echo "no clock yet ($OPS/clock.json)"; fi
  "$PY" - "$OPS" <<'EOF'
import csv, json, sys
from pathlib import Path
ops = Path(sys.argv[1])
c = json.loads((ops / "clock.json").read_text()) if (ops / "clock.json").exists() else {}
if c:
    print(f"simulated date : {c.get('clock')}   (moving to {c['moving_to']})" if c.get("moving_to")
          else f"simulated date : {c.get('clock')}   finished: {c.get('finished')}")
    print(f"next events    : {', '.join(c.get('next_events', [])) or '-'}")
s = ops / "status.json"
if s.exists():
    print(f"last           : {json.loads(s.read_text()).get('last')}")
def tail(name, n, cols):
    p = ops / name
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))[-n:]
    print(f"\n{name} (last {len(rows)})")
    for r in rows:
        print("  " + "  ".join(str(r.get(k, ""))[:w].ljust(w) for k, w in cols))
tail("steps.csv", 6, [("clock", 10), ("imerg_held_to", 10), ("chirts_held_to", 10),
                      ("fetched_days", 4), ("fetch_mb", 7), ("step_min", 5), ("note", 60)])
tail("timeline.csv", 8, [("sim_date", 10), ("truth", 6), ("event", 8), ("days_visible", 3),
                         ("crps_graphcast", 6), ("crps_ifs", 6), ("wall_min", 5),
                         ("action", 50)])
tail("fetch_log.csv", 4, [("fetched_utc", 25), ("truth", 6), ("day", 10),
                          ("cells_valid", 6), ("mean", 7)])
EOF
  echo
  squeue -u "$USER" -n fc-ops-live,fc-ops-score,fc-ops-dash,fc-ops-dash26 \
         -o "%.10i %.9P %.13j %.2t %.10M %R" 2>/dev/null
  pgrep -f runner_login.sh >/dev/null && echo "runner_login.sh: running on $(hostname)"
  pgrep -f ops_cluster/live.sh >/dev/null && echo "live.sh: a live pass is running on $(hostname)"
  log=$(ls -t "$REPO/$SIM"/live.log "$REPO/$SIM"/runner.log "$REPO"/fc-ops-live-*.log 2>/dev/null | head -1)
  if [ -n "$log" ]; then echo; echo "── $(basename "$log")"; tail -n 6 "$log"; fi
  where=$REPO/$SIM/dashboard.where
  [ -f "$where" ] && read -r node port < "$where" && \
    echo && echo "dashboard: ssh -N -L $port:$node:$port wits-cluster  →  http://localhost:$port"
}

if [ "${1:-}" = "--once" ]; then show; exit 0; fi
while true; do show; sleep 30; done

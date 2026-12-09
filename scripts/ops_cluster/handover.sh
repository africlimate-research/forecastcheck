#!/usr/bin/env bash
# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
#
# The simulated handover (change P), run on the machine that holds the harmonised data:
# copy to the agency machine (here wits-cluster) what an agency receives at go-live —
# the harmonised past up to the year before the experiment, and the forecasts — and
# nothing of the experiment year's truth, which the runner must download itself.
#
#   scripts/ops_cluster/handover.sh                 # dry run: list what would be copied
#   scripts/ops_cluster/handover.sh --apply
#
# Copied into  wits-cluster:~/forecastcheck-ops/data/tanzania/ :
#   truth/imerg/gridded/precipitation/2016-2024.nc
#   truth/chirts/gridded/temperature_max/2016-2024.nc
#   forecast/gridded/{precipitation,temperature_max}/2016-2025/{MODELS}/{LEADS}h.nc
#     (LEADS: lead hours, default every lead day 1-9; LEADS=24 copies day 1 only)
#
# The 2026 replay (forecasts harmonised online, not handed over): the archive to 2025,
# the AIFS models, its own folder:
#   LAST_ARCHIVE=2025 MODELS="ifs aifs_single aifs_ens" \
#     DEST=forecastcheck-ops/data_2026/tanzania scripts/ops_cluster/handover.sh --apply
#   assets/
# then HANDOVER.txt (what came, sizes, sha256) and a check that no 2025 truth is there.
set -euo pipefail
HOST=${HOST:-wits-cluster}
DEST=${DEST:-forecastcheck-ops/data/tanzania}
LAST_ARCHIVE=${LAST_ARCHIVE:-2024}
EXPERIMENT=$((LAST_ARCHIVE + 1))
LEADS=${LEADS:-"24 48 72 96 120 144 168 192 216"}
MODELS=${MODELS:-"graphcast ifs"}
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1
cd "$(dirname "$0")/../../data/tanzania"

files=()
for y in $(seq 2016 "$LAST_ARCHIVE"); do
  files+=("truth/imerg/gridded/precipitation/$y.nc" "truth/chirts/gridded/temperature_max/$y.nc")
done
for v in precipitation temperature_max; do
  for y in $(seq 2016 "$EXPERIMENT"); do
    for m in $MODELS; do
      for h in $LEADS; do
        f="forecast/gridded/$v/$y/$m/${h}h.nc"; [ -f "$f" ] && files+=("$f")
      done
    done
  done
done
for f in assets/*; do files+=("$f"); done

du -ch "${files[@]}" | tail -1 | sed 's/total/to copy/'
if [ $APPLY -eq 0 ]; then printf '%s\n' "${files[@]}"; echo "(dry run: --apply copies)"; exit 0; fi

printf '%s\n' "${files[@]}" > /tmp/handover_list.$$
ssh "$HOST" "mkdir -p $DEST"
rsync -a --files-from=/tmp/handover_list.$$ ./ "$HOST:$DEST/"
rm -f /tmp/handover_list.$$
ssh "$HOST" "cd $DEST && {
  echo 'Handover to the agency machine (simulated), $(date -u +%Y-%m-%dT%H:%MZ)'
  echo 'Harmonised archive up to $LAST_ARCHIVE; forecasts to $EXPERIMENT; no $EXPERIMENT truth.'
  echo; find truth forecast assets -type f | sort | xargs sha256sum
} > HANDOVER.txt
  if ls truth/*/gridded/*/$EXPERIMENT.nc >/dev/null 2>&1; then echo 'ERROR: $EXPERIMENT truth present'; exit 1; fi
  echo \"handover: \$(grep -c '  ' HANDOVER.txt) files, \$(du -sh . | cut -f1); no $EXPERIMENT truth: ok\""

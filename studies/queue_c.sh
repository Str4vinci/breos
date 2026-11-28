#!/usr/bin/env bash
# Follow-up 2026-11-28: after 18b, on an idle machine: pin the 0.8.0 step (#460/#466/#467) and A/B #522 vs its parent.
set -u
cd "$(dirname "$0")/23_asv"
log() { echo "$(date '+%F %T') $*"; }
while systemctl --user is-active -q breos-s18b; do sleep 60; done
log "23c start"
asv run 2c47b2ac^! --machine lepabe; asv run 4482c889^! --machine lepabe
log "23c continuous"
asv continuous bd6c74b1 571dd0c1 --machine lepabe --factor 1.05 -a repeat=7 > ../23_asv_continuous.log 2>&1; log "23c continuous end $?"
asv publish; log "23c end"

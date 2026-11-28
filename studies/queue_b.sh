#!/usr/bin/env bash
# Follow-up added 2026-11-28: study 18b, after the main queue (so 20/23 timings stay alone).
set -u
cd "$(dirname "$0")"
log() { echo "$(date '+%F %T') $*"; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
while systemctl --user is-active -q breos-s17-23-queue; do sleep 60; done
log "18b start"; (cd 18_any_time_replacement && uv run python run_anytime_b.py --workers 10); log "18b end $?"

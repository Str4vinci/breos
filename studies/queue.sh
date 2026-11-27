#!/usr/bin/env bash
# Studies 17-23, one after another. Every step is resumable: rerunning skips finished outputs.
# Timing studies (20, 23) run last and alone, so nothing else loads the machine.
set -u
cd "$(dirname "$0")"
log() { echo "$(date '+%F %T') $*"; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
W=10

log "17b policy start"; (cd 17_economic_at_scale && uv run python run_policy.py --workers $W); log "17b end $?"
log "17a grid start"; (cd 17_economic_at_scale && uv run python run_grid.py --workers $W); log "17a end $?"
log "18 start"; (cd 18_any_time_replacement && uv run python run_anytime.py --workers $W); log "18 end $?"
log "19 start"
(cd 19_economic_fuzz && uv run python fuzz.py opt --count 2000 --workers $W); log "19 opt end $?"
(cd 19_economic_fuzz && uv run python fuzz.py mc --count 300 --workers $W); log "19 mc end $?"
(cd 19_economic_fuzz && uv run python fuzz.py app --count 3000 --workers $W); log "19 app end $?"
log "21 start"; (cd 21_ss_margin && uv run python run_grid.py --workers $W); log "21 end $?"
log "22 start"
for space in az180 az180-berlin az180-colorado az180-high_load az180-cheap_battery; do
  (cd 22_nsga_pop_scaling && uv run python run_scaling.py "$space" flat,bi_greedy --seeds 1-50 --workers $W) || log "22 $space failed"
done
log "22 end"
log "20 start"; (cd 20_branch_runtime && uv run python run_runtime.py --repeat 3); log "20 end $?"
log "23 start"
(cd 23_asv && asv run HASHFILE:commits.txt --machine lepabe --skip-existing-successful --launch-method spawn) ; log "23 run end $?"
(cd 23_asv && asv publish) ; log "23 publish end $?"
log "queue done"

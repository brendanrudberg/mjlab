#!/usr/bin/env bash
# Final C1 runs: every method at the entropy its sweep selected, on fresh seeds
# (not the sweep's), trained longer, scored with the same rule, and put through
# the push-recovery test (push_eval.py).
#
# Usage (from the repo root), after the sweep's summary exists:
#   SWEEP_SUMMARY=logs/rsl_rl/c1_velocity/sweep2_summary_3500.yaml \
#     setsid nohup src/mjlab/scripts/final_runs.sh > logs/final1.log 2>&1 < /dev/null &
# Settings from the environment, with these defaults:
#   SWEEP=final1 ITERS=5000 PARALLEL=5 METHODS="cat vanilla penalized"
#   SEEDS="3 4 5 6 7"
set -euo pipefail

: "${SWEEP_SUMMARY:?path to the sweep summary yaml}"
export SWEEP=${SWEEP:-final1}
export ITERS=${ITERS:-5000}
PARALLEL=${PARALLEL:-5}
METHODS=${METHODS:-"cat vanilla penalized"}
SEEDS=${SEEDS:-"3 4 5 6 7"}
export LOGS=logs/rsl_rl/c1_velocity
export PUSH_EVAL=1  # the final comparison includes the push-recovery test
mkdir -p "logs/$SWEEP"
# shellcheck source=c1_job.sh
source "$(dirname "$0")/c1_job.sh"

# Each method's winning setting. A penalized winner with a penalty weight other
# than the default 1 runs as method penalized-w<w> (task ...-Penalized-W<w>).
declare -A ENTROPY LABEL
for method in $METHODS; do
  read -r label entropy < <(uv run python -c "
import yaml
w = yaml.safe_load(open('$SWEEP_SUMMARY'))['winners']['$method']
pw = w.get('penalty_weight')
print('$method' if pw in (None, 1.0) else f'$method-w{pw:g}', w['entropy'])")
  ENTROPY[$method]=$entropy LABEL[$method]=$label
  echo "$method: ${LABEL[$method]}, entropy ${ENTROPY[$method]} (from $SWEEP_SUMMARY)"
done

for seed in $SEEDS; do
  for method in $METHODS; do
    echo "${LABEL[$method]} ${ENTROPY[$method]} $seed"
  done
done | xargs -P "$PARALLEL" -L 1 bash -c 'job "$@"' _

uv run src/mjlab/scripts/sweep_eval.py summary "$SWEEP" --iter "$ITERS"
uv run src/mjlab/scripts/push_eval.py summary "$SWEEP" --iter "$ITERS"

#!/usr/bin/env bash
# Entropy sweep for the C1 method comparison: every method gets the same grid
# and seeds, and each method's best entropy is picked by the rule written down in
# sweep_eval.py before any results.
#
# Usage (from the repo root), e.g. in the background:
#   SWEEP=sweep2 setsid nohup src/mjlab/scripts/entropy_sweep.sh \
#     > logs/sweep2.log 2>&1 < /dev/null &
# Several invocations (e.g. one per method) can share a SWEEP name; the summary
# then scores all of them together, which the selection rule requires.
# Settings come from the environment, with these defaults:
#   SWEEP=sweep2 ITERS=3500 PARALLEL=5 METHODS="cat vanilla penalized"
#   SEEDS="1 2"
#   ENTROPIES="0.005 0.01 0.02 0.05 0.1"
#
# Each job trains to model_<ITERS>.pt, then evaluates it (see c1_job.sh).
# 5 runs at once was the best measured throughput on the shared RTX 5070.
set -euo pipefail

export SWEEP=${SWEEP:-sweep2}
export ITERS=${ITERS:-3500}
PARALLEL=${PARALLEL:-5}
METHODS=${METHODS:-"cat vanilla penalized"}
SEEDS=${SEEDS:-"1 2"}
ENTROPIES=${ENTROPIES:-"0.005 0.01 0.02 0.05 0.1"}
export LOGS=logs/rsl_rl/c1_velocity
mkdir -p "logs/$SWEEP"

# shellcheck source=c1_job.sh
source "$(dirname "$0")/c1_job.sh"

# Seed 1 of every setting first, so a complete first pass exists early.
for seed in $SEEDS; do
  for entropy in $ENTROPIES; do
    for method in $METHODS; do
      echo "$method $entropy $seed"
    done
  done
done | xargs -P "$PARALLEL" -L 1 bash -c 'job "$@"' _

uv run src/mjlab/scripts/sweep_eval.py summary "$SWEEP" --iter "$ITERS"

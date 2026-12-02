#!/usr/bin/env bash
# Entropy sweep for the C1 method comparison: every method gets the same grid
# and seeds, and each method's best entropy is picked by the rule in
# sweep_eval.py (lowest tracking error among settings with < 1% falls).
#
# Usage (from the repo root), e.g. in the background:
#   nohup src/mjlab/scripts/entropy_sweep.sh > logs/sweep1.log 2>&1 &
# Settings come from the environment, with these defaults:
#   SWEEP=sweep1 ITERS=3500 PARALLEL=5 METHODS="cat vanilla" SEEDS="1 2"
#   ENTROPIES="0.005 0.01 0.02 0.05 0.1"
#
# Each job trains to model_<ITERS>.pt, then scores it (sweep_eval.py eval).
# Run folders are <timestamp>_<SWEEP>_<method>_ent<entropy>_s<seed>.
# 5 runs at once was the best measured throughput on the shared RTX 5070.
set -euo pipefail

export SWEEP=${SWEEP:-sweep1}
export ITERS=${ITERS:-3500}
PARALLEL=${PARALLEL:-5}
METHODS=${METHODS:-"cat vanilla"}
SEEDS=${SEEDS:-"1 2"}
ENTROPIES=${ENTROPIES:-"0.005 0.01 0.02 0.05 0.1"}
export LOGS=logs/rsl_rl/c1_velocity
mkdir -p "logs/$SWEEP"

job() {
  local method=$1 entropy=$2 seed=$3 task
  case $method in
    cat) task=Mjlab-Velocity-Flat-C1 ;;
    vanilla) task=Mjlab-Velocity-Flat-C1-Vanilla ;;
    penalized) task=Mjlab-Velocity-Flat-C1-Penalized ;;
    *) echo "unknown method $method" >&2; return 1 ;;
  esac
  local name="${SWEEP}_${method}_ent${entropy}_s${seed}"
  echo "$(date +%H:%M) start $name"
  # The last checkpoint written is model_<max_iterations - 1>.
  uv run train "$task" --agent.max-iterations $((ITERS + 1)) \
    --agent.run-name "$name" --agent.seed "$seed" \
    --agent.algorithm.entropy-coef "$entropy" --agent.logger tensorboard \
    > "logs/$SWEEP/$name.train.log" 2>&1 || { echo "FAILED train $name"; return 0; }
  local dir
  dir=$(ls -d "$LOGS"/*_"$name" | tail -1)
  uv run src/mjlab/scripts/sweep_eval.py eval "$dir" --iter "$ITERS" \
    > "logs/$SWEEP/$name.eval.log" 2>&1 || { echo "FAILED eval $name"; return 0; }
  echo "$(date +%H:%M) done  $(tail -1 "logs/$SWEEP/$name.eval.log")"
}
export -f job

# Seed 1 of every setting first, so a complete first pass exists early.
for seed in $SEEDS; do
  for entropy in $ENTROPIES; do
    for method in $METHODS; do
      echo "$method $entropy $seed"
    done
  done
done | xargs -P "$PARALLEL" -L 1 bash -c 'job "$@"' _

uv run src/mjlab/scripts/sweep_eval.py summary "$SWEEP" --iter "$ITERS"

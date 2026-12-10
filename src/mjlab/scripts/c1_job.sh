# Shared by entropy_sweep.sh and final_runs.sh: train one C1 run, then score it.
# Expects SWEEP, ITERS and LOGS in the environment; PUSH_EVAL=1 also runs the
# push-recovery test (push_eval.py).
#   job <method> <entropy> <seed>
# Run folder: <timestamp>_<SWEEP>_<method>_ent<entropy>_s<seed>.

job() {
  local method=$1 entropy=$2 seed=$3 task
  case $method in
    cat) task=Mjlab-Velocity-Flat-C1 ;;
    vanilla) task=Mjlab-Velocity-Flat-C1-Vanilla ;;
    penalized) task=Mjlab-Velocity-Flat-C1-Penalized ;;
    penalized-w*) task=Mjlab-Velocity-Flat-C1-Penalized-W${method#penalized-w} ;;
    cat-m*) task=Mjlab-Velocity-Flat-C1-CatMatched${method#cat-m} ;;
    cat-p*) task=Mjlab-Velocity-Flat-C1-Pmax${method#cat-p} ;;
    hinge-a*) task=Mjlab-Velocity-Flat-C1-Hinge-A${method#hinge-a} ;;
    penalized-gauss) task=Mjlab-Velocity-Flat-C1-Penalized-Gauss ;;
    penalized-cbf*) task=Mjlab-Velocity-Flat-C1-Penalized-Cbf${method#penalized-cbf} ;;
    vanilla-prog) task=Mjlab-Velocity-Flat-C1-Vanilla-Prog ;;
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
  if [ "${PUSH_EVAL:-0}" = 1 ]; then
    uv run src/mjlab/scripts/push_eval.py eval "$dir" --iter "$ITERS" \
      > "logs/$SWEEP/$name.push.log" 2>&1 || echo "FAILED push eval $name"
  fi
  # Record the run's task, constraints, penalty and decisions (run_info.yaml).
  uv run src/mjlab/scripts/run_record.py "$dir" > "logs/$SWEEP/$name.record.log" 2>&1 \
    || echo "FAILED record $name"
  echo "$(date +%H:%M) done  $(tail -1 "logs/$SWEEP/$name.eval.log")"
}
export -f job

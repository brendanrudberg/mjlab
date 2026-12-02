"""Score the runs of a C1 hyperparameter sweep and pick each method's setting.

Usage:
  uv run src/mjlab/scripts/sweep_eval.py eval <run_dir> --iter N
  uv run src/mjlab/scripts/sweep_eval.py summary <sweep_name> --iter N

`eval` scores one run's checkpoint model_<N>.pt and writes
<run_dir>/sweep_eval_<N>.json (skipped if it exists). `summary` collects every
run under logs/rsl_rl/c1_velocity whose folder name contains <sweep_name>,
groups runs by method and swept value, and applies the selection rule.

Selection rule, fixed before the first sweep (2026-12-02):
  Each run is evaluated at its final checkpoint on fixed forward commands
  CMDS, ENVS robots per command for STEPS steps each (deterministic policy, play
  config, first second after every reset excluded; see compare_policies.py).
    tracking error = mean over commands of mean |vx - cmd|, each command
                     weighted equally
    fall rate      = falls / (ENVS * number of commands), i.e. falls per robot
                     per 10 s run
  A setting's scores are the means over its seeds. Settings with a fall rate of
  1% or more are ineligible; among the rest, the lowest tracking error wins.
"""

import argparse
import importlib.util
import json
import re
from pathlib import Path

import yaml

CMDS = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
ENVS = 64
STEPS = 500  # 10 s
MAX_FALL_RATE = 0.01
LOG_ROOT = Path("logs/rsl_rl/c1_velocity")


def _load_compare_policies():
  path = Path(__file__).with_name("compare_policies.py")
  spec = importlib.util.spec_from_file_location("compare_policies", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def run_info(run_dir: Path) -> dict:
  """Method, entropy and seed of a run, from its folder name and agent.yaml."""
  text = (run_dir / "params" / "agent.yaml").read_text()
  entropy = float(re.search(r"entropy_coef: ([0-9.e-]+)", text).group(1))  # type: ignore[union-attr]
  seed = int(re.search(r"^seed: (\d+)", text, re.M).group(1))  # type: ignore[union-attr]
  method = re.search(r"_(cat|vanilla|penalized)_", run_dir.name)
  assert method is not None, f"no method in run name {run_dir.name}"
  return {"method": method.group(1), "entropy": entropy, "seed": seed}


def evaluate_run(run_dir: Path, iteration: int) -> dict:
  out = run_dir / f"sweep_eval_{iteration}.json"
  if out.exists():
    return json.loads(out.read_text())
  ckpt = run_dir / f"model_{iteration}.pt"
  assert ckpt.exists(), f"missing {ckpt}"
  result = _load_compare_policies().evaluate(ckpt, CMDS, ENVS, STEPS)["results"]
  errs = [result[c]["err"] for c in CMDS]
  falls = sum(result[c]["falls"] for c in CMDS)
  score = {
    **run_info(run_dir),
    "run": run_dir.name,
    "iteration": iteration,
    "tracking_error": sum(errs) / len(errs),
    "fall_rate": falls / (ENVS * len(CMDS)),
    "per_command": {
      str(c): {k: result[c][k] for k in ("vx", "err", "falls", "hip_rms", "knee_rms")}
      for c in CMDS
    },
  }
  out.write_text(json.dumps(score, indent=1))
  return score


def summary(sweep: str, iteration: int) -> None:
  runs = sorted(d for d in LOG_ROOT.iterdir() if sweep in d.name and d.is_dir())
  scores = []
  for d in runs:
    f = d / f"sweep_eval_{iteration}.json"
    if f.exists():
      scores.append(json.loads(f.read_text()))
    else:
      print(f"not evaluated yet: {d.name}")
  groups: dict[tuple[str, float], list[dict]] = {}
  for s in scores:
    groups.setdefault((s["method"], s["entropy"]), []).append(s)

  print(f"\n{sweep} at iteration {iteration}")
  print(f"{'method':10s} {'entropy':>8s} {'seeds':>5s} {'err':>7s} {'falls':>7s}")
  best: dict[str, tuple[float, float]] = {}
  for (method, entropy), group in sorted(groups.items()):
    err = sum(s["tracking_error"] for s in group) / len(group)
    fall = sum(s["fall_rate"] for s in group) / len(group)
    eligible = fall < MAX_FALL_RATE
    mark = "" if eligible else "  (falls >= 1%)"
    print(f"{method:10s} {entropy:8g} {len(group):5d} {err:7.3f} {fall:7.1%}{mark}")
    if eligible and (method not in best or err < best[method][1]):
      best[method] = (entropy, err)
  print()
  for method in sorted({m for m, _ in groups}):
    if method in best:
      entropy, err = best[method]
      print(f"winner {method}: entropy {entropy:g} (tracking error {err:.3f} m/s)")
    else:
      print(f"winner {method}: none eligible (every setting falls >= 1%)")
  out = LOG_ROOT / f"{sweep}_summary_{iteration}.yaml"
  out.write_text(yaml.safe_dump({"scores": scores, "winners": best}))
  print(f"\nsaved {out}")


def main() -> None:
  parser = argparse.ArgumentParser()
  sub = parser.add_subparsers(dest="cmd", required=True)
  p_eval = sub.add_parser("eval")
  p_eval.add_argument("run_dir", type=Path)
  p_eval.add_argument("--iter", type=int, required=True)
  p_sum = sub.add_parser("summary")
  p_sum.add_argument("sweep")
  p_sum.add_argument("--iter", type=int, required=True)
  args = parser.parse_args()
  if args.cmd == "eval":
    s = evaluate_run(args.run_dir, args.iter)
    print(
      f"{s['run']}: error {s['tracking_error']:.3f} m/s, falls {s['fall_rate']:.1%}"
    )
  else:
    summary(args.sweep, args.iter)


if __name__ == "__main__":
  main()

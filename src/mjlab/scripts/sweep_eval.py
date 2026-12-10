"""Score C1 runs and pick each method's setting.

Usage:
  uv run src/mjlab/scripts/sweep_eval.py eval <run_dir> --iter N
  uv run src/mjlab/scripts/sweep_eval.py summary <name> --iter N

`eval` evaluates one run's checkpoint model_<N>.pt on every command in CMDS and
writes <run_dir>/sweep_eval_<N>.json (skipped if it exists). `summary` collects
every run under logs/rsl_rl/c1_velocity whose folder name contains <name>
(all methods together), scores them, and applies the selection rule.

Scoring and selection rule, fixed before any sweep results (2026-12-02):
  Evaluation: each run's final checkpoint on fixed forward commands CMDS, ENVS
  robots per command for STEPS steps each (deterministic policy, play config,
  first second after every reset excluded; see compare_policies.py).
  Scored commands: a run's top forward speed is its highest mean actual speed at
  any positive command, and its top backward speed its most negative mean speed
  at any negative command. The scored commands are those in CMDS between the
  most negative top backward speed and the highest top forward speed reached by
  any run in the summary, so every run is scored on the same commands and
  commands no method can reach don't decide the result.
    tracking error = mean over scored commands of mean |vx - cmd|, each command
                     weighted equally
    fall rate      = falls / (ENVS * number of scored commands), i.e. falls per
                     robot per 10 s run
  A setting's scores are the means over its seeds. Settings with a fall rate of
  1% or more are ineligible, and the lowest tracking error among the rest wins.
  If no setting of a method is eligible, its lowest fall rate wins.

Also reported, descriptively (not used for selection), for each method's
winning setting on the scored commands:
  the share of steps violating each of CaT's constraints (measured the same way
  for every method, as CaT's training logs it), the share of steps with both
  feet in the air (flight), the symmetry index of left vs right mean swing time
  (|L - R| / mean; 0 = symmetric) and the touchdown balance (min / max count).
"""

import argparse
import importlib.util
import json
import re
from pathlib import Path
from typing import TypeVar

import yaml

# -2 to 5 m/s in 0.5 m/s steps: the curriculum's full command range.
CMDS = [x / 2 for x in range(-4, 11)]
ENVS = 64
STEPS = 500  # 10 s
MAX_FALL_RATE = 0.01
LOG_ROOT = Path("logs/rsl_rl/c1_velocity")
K = TypeVar("K")


def _load_compare_policies():
  path = Path(__file__).with_name("compare_policies.py")
  spec = importlib.util.spec_from_file_location("compare_policies", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


METHOD_RE = re.compile(r"_(cat|vanilla|penalized|hinge)(?:-[a-z]+[0-9.]*)?_")


def run_info(run_dir: Path) -> dict:
  """Method, entropy and seed of a run, from its folder name and agent.yaml."""
  text = (run_dir / "params" / "agent.yaml").read_text()
  entropy = float(re.search(r"entropy_coef: ([0-9.e-]+)", text).group(1))  # type: ignore[union-attr]
  seed = int(re.search(r"^seed: (\d+)", text, re.M).group(1))  # type: ignore[union-attr]
  method = METHOD_RE.search(run_dir.name)
  assert method is not None, f"no method in run name {run_dir.name}"
  info = {"method": method.group(1), "entropy": entropy, "seed": seed}
  return info | {"penalty_weight": penalty_weight({**info, "run": run_dir.name})}


def penalty_weight(record: dict) -> float | None:
  """Penalized runs' penalty weight w, from the run name (..._penalized-w3_...);
  1.0 (the default) when the name has none; the hinge baseline's alpha
  (..._hinge-a0.1_...); None for other methods."""
  if record["method"] == "hinge":  # the hinge baseline's alpha
    a = re.search(r"_hinge-a([0-9.]+)_", record["run"])
    return float(a.group(1)) if a else None
  if record["method"] != "penalized":
    return None
  w = re.search(r"_penalized-w([0-9.]+)_", record["run"])
  return float(w.group(1)) if w else 1.0


def evaluate_run(run_dir: Path, iteration: int) -> dict:
  out = run_dir / f"sweep_eval_{iteration}.json"
  if out.exists():
    return json.loads(out.read_text())
  ckpt = run_dir / f"model_{iteration}.pt"
  assert ckpt.exists(), f"missing {ckpt}"
  result = _load_compare_policies().evaluate(ckpt, CMDS, ENVS, STEPS)["results"]
  keys = (
    "vx",
    "err",
    "falls",
    "hip_rms",
    "knee_rms",
    "vel_pk",
    "cot",
    "violations",
    "flight",
    "swing_si",
    "balance",
  )
  record = {
    **run_info(run_dir),
    "run": run_dir.name,
    "iteration": iteration,
    "envs": ENVS,
    "steps": STEPS,
    "per_command": {str(c): {k: result[c][k] for k in keys} for c in CMDS},
  }
  out.write_text(json.dumps(record, indent=1))
  return record


def top_speeds(record: dict) -> tuple[float, float]:
  """(top backward, top forward) mean speed a run reached at any command."""
  # NaN = unmeasured (every robot fell early at that command); skipped.
  per = {
    float(c): v["vx"] for c, v in record["per_command"].items() if v["vx"] == v["vx"]
  }
  back = min((vx for c, vx in per.items() if c < 0), default=0.0)
  fwd = max((vx for c, vx in per.items() if c > 0), default=0.0)
  return back, fwd


def scored_commands(records: list[dict]) -> list[float]:
  speeds = [top_speeds(r) for r in records]
  lo = min(b for b, _ in speeds)
  hi = max(f for _, f in speeds)
  return [c for c in CMDS if lo <= c <= hi]


def score(record: dict, cmds: list[float]) -> tuple[float, float]:
  """(tracking error, fall rate) of one run on the scored commands."""
  per = {float(c): v for c, v in record["per_command"].items()}
  err = sum(per[c]["err"] for c in cmds) / len(cmds)
  falls = sum(per[c]["falls"] for c in cmds) / (record["envs"] * len(cmds))
  return err, falls


def select(settings: dict[K, tuple[float, float]]) -> K:
  """The winning value among {value: (tracking error, fall rate)}."""
  eligible = {v: s for v, s in settings.items() if s[1] < MAX_FALL_RATE}
  if eligible:
    return min(eligible, key=lambda v: eligible[v][0])
  return min(settings, key=lambda v: settings[v][1])


def _mean(values: list[float]) -> float:
  values = [v for v in values if v == v]  # drop NaN (e.g. no steps at 0 m/s)
  return sum(values) / len(values) if values else float("nan")


def gait_table(records: list[dict], cmds: list[float]) -> dict[str, dict]:
  """Per method: constraint violation shares, flight share and symmetry,
  averaged over the given runs and the scored commands. summary() passes each
  method's winning setting's runs only. Descriptive; not part of the selection
  rule."""
  out: dict[str, dict] = {}
  for method in sorted({r["method"] for r in records}):
    rows = [
      r["per_command"][str(c)]
      for r in records
      if r["method"] == method
      for c in cmds
      if "violations" in r["per_command"][str(c)]
    ]
    if not rows:
      continue
    out[method] = {
      "flight": _mean([row["flight"] for row in rows]),
      "swing_si": _mean([row["swing_si"] for row in rows]),
      "balance": _mean([row["balance"] for row in rows]),
      # Runs evaluated before a constraint existed lack its key; average over
      # the runs that have it.
      "violations": {
        k: _mean([row["violations"][k] for row in rows if k in row["violations"]])
        for k in dict.fromkeys(k for row in rows for k in row["violations"])
      },
    }
  return out


def summary(name: str, iteration: int) -> None:
  runs = sorted(d for d in LOG_ROOT.iterdir() if name in d.name and d.is_dir())
  records = []
  for d in runs:
    f = d / f"sweep_eval_{iteration}.json"
    if f.exists():
      records.append(json.loads(f.read_text()))
    else:
      print(f"not evaluated: {d.name}")
  if not records:
    print("nothing to summarize")
    return

  cmds = scored_commands(records)
  print(f"\n{name} at iteration {iteration}: {len(records)} runs")
  for r in records:
    back, fwd = top_speeds(r)
    print(f"  {r['run']}: top speeds {back:+.2f} / {fwd:+.2f} m/s")
  print(f"scored commands: {cmds[0]:+.1f} to {cmds[-1]:+.1f} m/s ({len(cmds)})")

  # A setting is (entropy, penalty weight); the weight is None except for
  # penalized, whose setting is chosen over both by the same rule.
  Setting = tuple[float, float | None]
  groups: dict[tuple[str, Setting], list[tuple[float, float]]] = {}
  for r in records:
    key = (r["method"], (r["entropy"], penalty_weight(r)))
    groups.setdefault(key, []).append(score(r, cmds))
  table: dict[str, dict[Setting, tuple[float, float]]] = {}
  counts: dict[tuple[str, Setting], int] = {}
  print(
    f"\n{'method':10s} {'entropy':>8s} {'w':>4s} {'seeds':>5s} {'err':>7s} {'falls':>7s}"
  )
  for (method, setting), scores in sorted(
    groups.items(), key=lambda kv: (kv[0][0], kv[0][1][0], kv[0][1][1] or 0.0)
  ):
    err = sum(s[0] for s in scores) / len(scores)
    fall = sum(s[1] for s in scores) / len(scores)
    table.setdefault(method, {})[setting] = (err, fall)
    counts[(method, setting)] = len(scores)
    entropy, w = setting
    w_str = "" if w is None else f"{w:g}"
    mark = "" if fall < MAX_FALL_RATE else "  (falls >= 1%)"
    print(
      f"{method:10s} {entropy:8g} {w_str:>4s} {len(scores):5d} {err:7.3f}"
      f" {fall:7.1%}{mark}"
    )

  winners = {}
  print()
  for method, settings in sorted(table.items()):
    best = select(settings)
    err, fall = settings[best]
    entropy, w = best
    w_note = "" if w is None else f", penalty weight {w:g}"
    note = "" if fall < MAX_FALL_RATE else " (none eligible: lowest fall rate)"
    print(
      f"winner {method}: entropy {entropy:g}{w_note}, error {err:.3f} m/s,"
      f" falls {fall:.1%}{note}"
    )
    winners[method] = {
      "entropy": entropy,
      "penalty_weight": w,
      "tracking_error": err,
      "fall_rate": fall,
    }
  # Only the winners' runs: other settings (e.g. ones that fall constantly)
  # would otherwise dominate a method's numbers.
  won = {m: (w["entropy"], w["penalty_weight"]) for m, w in winners.items()}
  gait = gait_table(
    [r for r in records if (r["entropy"], penalty_weight(r)) == won[r["method"]]],
    cmds,
  )
  if gait:
    names = list(dict.fromkeys(k for g in gait.values() for k in g["violations"]))
    print(
      "\ngait and CaT constraint violations (share of steps), winning settings,"
      " scored commands:"
    )
    print(
      f"{'method':10s} {'flight':>7s} {'swingSI':>7s} {'L/R':>5s} " + " ".join(names)
    )
    for method, g in gait.items():
      viol = " ".join(
        f"{g['violations'].get(k, float('nan')):{len(k)}.1%}" for k in names
      )
      print(
        f"{method:10s} {g['flight']:7.1%} {g['swing_si']:7.2f} {g['balance']:5.2f} {viol}"
      )
  out = LOG_ROOT / f"{name}_summary_{iteration}.yaml"
  out.write_text(
    yaml.safe_dump(
      {
        "scored_commands": cmds,
        "winners": winners,
        "gait": gait,
        "settings": [
          {
            "method": m,
            "entropy": float(e),
            "penalty_weight": w,
            "seeds": counts[(m, (e, w))],
            "tracking_error": s[0],
            "fall_rate": s[1],
          }
          for m, v in table.items()
          for (e, w), s in v.items()
        ],
      }
    )
  )
  print(f"\nsaved {out}")


def main() -> None:
  parser = argparse.ArgumentParser()
  sub = parser.add_subparsers(dest="cmd", required=True)
  p_eval = sub.add_parser("eval")
  p_eval.add_argument("run_dir", type=Path)
  p_eval.add_argument("--iter", type=int, required=True)
  p_sum = sub.add_parser("summary")
  p_sum.add_argument("name")
  p_sum.add_argument("--iter", type=int, required=True)
  args = parser.parse_args()
  if args.cmd == "eval":
    r = evaluate_run(args.run_dir, args.iter)
    back, fwd = top_speeds(r)
    print(f"{r['run']}: top speeds {back:+.2f} / {fwd:+.2f} m/s")
  else:
    summary(args.name, args.iter)


if __name__ == "__main__":
  main()

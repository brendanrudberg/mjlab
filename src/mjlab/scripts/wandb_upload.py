"""Upload selected C1 runs' TensorBoard logs to wandb.

Usage:
  uv run src/mjlab/scripts/wandb_upload.py <run_dir> [<run_dir> ...] \
    [--project mjlab] [--group final1] [--dry-run]

The sweep and final runs log to TensorBoard only, so wandb isn't cluttered with
every sweep run. This uploads just the runs named on the command line: each
becomes a wandb run named after its folder, with every scalar at its training
iteration, tagged with method, entropy and seed (from sweep_eval.run_info), and
its sweep_eval / push_eval results attached as summary values when present.

Every upload also carries the run's full record: run_info.yaml (written by
run_record.py if missing: task, commit, constraints, penalty, rewards, purpose
and decisions) goes into the wandb config, and run_info.yaml, params/env.yaml,
params/agent.yaml, git/mjlab.diff, the eval JSONs and any videos are attached
as files. A
run already on wandb (same name in the project) is updated in place: config
and files refreshed, history not re-logged.
"""

import argparse
import importlib.util
import json
import re
import tempfile
from pathlib import Path

import wandb
import yaml
from tensorboard.backend.event_processing.event_accumulator import (
  SCALARS,
  EventAccumulator,
)


def _run_info(run_dir: Path) -> dict:
  path = Path(__file__).with_name("sweep_eval.py")
  spec = importlib.util.spec_from_file_location("sweep_eval", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  if module.METHOD_RE.search(run_dir.name):
    return module.run_info(run_dir)
  # Exploratory runs from before 2026-12-02 carry no method in their name.
  text = (run_dir / "params" / "agent.yaml").read_text()
  entropy = re.search(r"entropy_coef: ([0-9.e-]+)", text)
  seed = re.search(r"^seed: (\d+)", text, re.M)
  return {
    "method": "unlabeled",
    "entropy": float(entropy.group(1)) if entropy else float("nan"),
    "seed": int(seed.group(1)) if seed else -1,
    "penalty_weight": None,
  }


def _run_record():
  path = Path(__file__).with_name("run_record.py")
  spec = importlib.util.spec_from_file_location("run_record", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def ensure_record(run_dir: Path) -> dict:
  """run_info.yaml for run_dir, writing it first if it doesn't exist."""
  f = run_dir / "run_info.yaml"
  if not f.exists():
    rr = _run_record()
    with tempfile.TemporaryDirectory(dir=Path.cwd().parent) as tmp:
      try:
        print(f"  run_info: {rr.record(run_dir, Path(tmp), force=False)}")
      finally:
        for wt in rr._WORKTREES.values():
          rr.git("worktree", "remove", "--force", str(wt))
        rr._WORKTREES.clear()
  return yaml.safe_load(f.read_text())


FILES = ("run_info.yaml", "params/env.yaml", "params/agent.yaml", "git/mjlab.diff")


def attach_files(run, run_dir: Path) -> None:
  names = [
    *FILES,
    *(p.name for p in run_dir.glob("*_eval_*.json")),
    *(str(p.relative_to(run_dir)) for p in run_dir.glob("videos/**/*.mp4")),
    *(["videos/SELECTION.txt"] if (run_dir / "videos/SELECTION.txt").exists() else []),
  ]
  for name in names:
    if (run_dir / name).exists():
      run.save(str(run_dir / name), base_path=str(run_dir), policy="now")


def existing_run_id(project: str, name: str) -> str | None:
  api = wandb.Api()
  try:
    runs = api.runs(f"{api.default_entity}/{project}", filters={"display_name": name})
    return runs[0].id if len(runs) else None
  except Exception:
    return None


def read_scalars(run_dir: Path) -> dict[int, dict[str, float]]:
  """{iteration: {tag: value}} from every events file in run_dir."""
  rows: dict[int, dict[str, float]] = {}
  for events in sorted(run_dir.glob("events.out.tfevents.*")):
    acc = EventAccumulator(str(events), size_guidance={SCALARS: 0})
    acc.Reload()
    for tag in acc.Tags()["scalars"]:
      if tag.endswith("/time"):  # rsl_rl's wall-clock copies (step = seconds)
        continue
      for e in acc.Scalars(tag):
        rows.setdefault(e.step, {})[tag] = e.value
  return rows


def eval_summary(run_dir: Path) -> dict[str, object]:
  """Final evaluation results, flattened for wandb's run summary."""
  out: dict[str, object] = {}
  for f in sorted(run_dir.glob("sweep_eval_*.json")):
    for cmd, v in json.loads(f.read_text())["per_command"].items():
      for key in ("vx", "err", "falls"):
        out[f"eval/cmd_{cmd}/{key}"] = v[key]
  for f in sorted(run_dir.glob("push_eval_*.json")):
    for cmd, row in json.loads(f.read_text())["results"].items():
      for push, v in row.items():
        out[f"push/cmd_{cmd}/dv_{push}/fall_rate"] = v["fall_rate"]
  return out


def upload(run_dir: Path, project: str, group: str | None, dry_run: bool) -> None:
  info = _run_info(run_dir)
  rows = read_scalars(run_dir)
  summary = eval_summary(run_dir)
  print(
    f"{run_dir.name}: {len(rows)} iterations, "
    f"{len({t for r in rows.values() for t in r})} scalars, "
    f"{len(summary)} eval values"
  )
  record = ensure_record(run_dir)
  config = {**info, "run_dir": str(run_dir), "record": record}
  for k in ("commit", "method_label", "purpose"):
    config[k] = record.get(k)
  code = record.get("code") or {}
  for k in ("task", "method_mechanism", "penalty_mode", "runner_class"):
    config[k] = code.get(k)
  if dry_run:
    return
  run_id = existing_run_id(project, run_dir.name)
  run = wandb.init(
    project=project,
    name=run_dir.name,
    group=group,
    id=run_id,
    resume="must" if run_id else None,
    config=config,
    tags=[info["method"], f"ent{info['entropy']:g}", f"seed{info['seed']}"],
    reinit="finish_previous",
  )
  if run_id:
    run.config.update(config, allow_val_change=True)
    print(f"  updated existing wandb run {run_id} (history kept)")
  else:
    for step in sorted(rows):
      run.log(rows[step], step=step)
  run.summary.update(summary)
  attach_files(run, run_dir)
  run.finish()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("run_dirs", nargs="+", type=Path)
  parser.add_argument("--project", default="mjlab")
  parser.add_argument("--group", default=None)
  parser.add_argument("--dry-run", action="store_true")
  args = parser.parse_args()
  for d in args.run_dirs:
    upload(d, args.project, args.group, args.dry_run)


if __name__ == "__main__":
  main()

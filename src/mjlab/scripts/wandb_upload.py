"""Upload selected C1 runs' TensorBoard logs to wandb.

Usage:
  uv run src/mjlab/scripts/wandb_upload.py <run_dir> [<run_dir> ...] \
    [--project mjlab] [--group final1] [--dry-run]

The sweep and final runs log to TensorBoard only, so wandb isn't cluttered with
every sweep run. This uploads just the runs named on the command line: each
becomes a wandb run named after its folder, with every scalar at its training
iteration, tagged with method, entropy and seed (from sweep_eval.run_info), and
its sweep_eval / push_eval results attached as summary values when present.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import wandb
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
  return module.run_info(run_dir)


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
  if dry_run:
    return
  run = wandb.init(
    project=project,
    name=run_dir.name,
    group=group,
    config={**info, "run_dir": str(run_dir)},
    tags=[info["method"], f"ent{info['entropy']:g}", f"seed{info['seed']}"],
    reinit="finish_previous",
  )
  for step in sorted(rows):
    run.log(rows[step], step=step)
  run.summary.update(summary)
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

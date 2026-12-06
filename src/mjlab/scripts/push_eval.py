"""Push-recovery test for C1 policies.

Usage:
  uv run src/mjlab/scripts/push_eval.py eval <run_dir> --iter N
  uv run src/mjlab/scripts/push_eval.py summary <name> --iter N

`eval` tests one run's checkpoint model_<N>.pt and writes
<run_dir>/push_eval_<N>.json (skipped if it exists). `summary` collects every
run under logs/rsl_rl/c1_velocity whose folder name contains <name> and
averages over each method's seeds.

Protocol, fixed before any results (2026-12-02):
  For each command in CMDS, ENVS_PER_PUSH robots per push size in PUSHES start
  together (deterministic policy, play config: no random pushes, friction and
  COM randomization on, motor overload model on). At PUSH_AT_S every robot's
  base gets an instantaneous forward velocity change of its push size, the same
  kind of kick as training's push_robot event (which uses |dv| <= 0.5 m/s).
    fell      = the episode ended within WINDOW_S after the push
    recovered = within WINDOW_S and without falling, a 0.25 s average of
                |vx - cmd| taken entirely after the push is under RECOVERY_TOL
                (so the earliest recovery time is about 0.25 s)
  A robot that fell before the push counts as fallen (it did not survive the
  push); n is the number still standing at the push. Reported per command and
  push, over all ENVS_PER_PUSH robots: fall rate, recovered share, median
  recovery time; and per direction, the largest push every command survives at
  >= 95%. (Changed 2026-12-05, before any real results: left out, a group in
  which every robot fell before the push read as 0% falls.)
"""

import argparse
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.config.c1.checkpoint_actuation import apply_trained_actuation
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

CMDS = [0.0, 1.0, 2.0]
PUSHES = [-1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5]  # dv in m/s, + = forward
ENVS_PER_PUSH = 64
PUSH_AT_S = 4.0
WINDOW_S = 3.0
RECOVERY_TOL = 0.2  # m/s
RECOVERY_AVG_S = 0.25
MIN_SURVIVAL = 0.95
LOG_ROOT = Path("logs/rsl_rl/c1_velocity")
TASK = "Mjlab-Velocity-Flat-C1"  # all methods share this env; see test_c1_tasks.py
DEVICE = "cuda:0"


def _run_info(run_dir: Path) -> dict:
  path = Path(__file__).with_name("sweep_eval.py")
  spec = importlib.util.spec_from_file_location("sweep_eval", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module.run_info(run_dir)


def analyze(
  vx: torch.Tensor,
  done: torch.Tensor,
  cmd: float,
  push_step: int,
  window_steps: int,
  avg_steps: int,
  dt: float,
) -> dict[str, torch.Tensor]:
  """Per-robot outcome from a rollout. vx, done: [T, B], one row per step.

  Returns boolean masks "included" (no fall before the push), "fell" and
  "recovered", and "recovery_s" (seconds after the push; inf if not recovered).
  """
  num_steps, num_envs = vx.shape
  end = min(push_step + window_steps, num_steps)
  before = done[:push_step].any(dim=0)
  after = done[push_step:end]
  fell = after.any(dim=0) & ~before
  # The first step that ended the episode after the push (end if none).
  first_done = torch.where(
    after.any(dim=0),
    after.float().argmax(dim=0),
    torch.full((num_envs,), end - push_step, device=vx.device),
  )
  err = (vx - cmd).abs()
  # Trailing average of |vx - cmd| over avg_steps, ending at each step.
  kernel = torch.ones(1, 1, avg_steps, device=vx.device) / avg_steps
  padded = torch.nn.functional.pad(err.T.unsqueeze(1), (avg_steps - 1, 0), "replicate")
  avg = torch.nn.functional.conv1d(padded, kernel).squeeze(1).T  # [T, B]
  steps_after = torch.arange(end - push_step, device=vx.device).unsqueeze(1)
  ok = (avg[push_step:end] < RECOVERY_TOL) & (steps_after < first_done)
  # Only averages taken entirely after the push count, so speed from before
  # the push can't read as an instant recovery. The earliest possible recovery
  # is therefore (avg_steps - 1) steps after the push.
  ok &= steps_after >= avg_steps - 1
  recovered = ok.any(dim=0) & ~before & ~fell
  recovery_s = torch.where(
    recovered,
    ok.float().argmax(dim=0).float() * dt,
    torch.full((num_envs,), float("inf"), device=vx.device),
  )
  return {
    "included": ~before,
    "fell": fell,
    "recovered": recovered,
    "recovery_s": recovery_s,
  }


def evaluate_run(run_dir: Path, iteration: int) -> dict:
  out = run_dir / f"push_eval_{iteration}.json"
  if out.exists():
    return json.loads(out.read_text())
  ckpt = run_dir / f"model_{iteration}.pt"
  assert ckpt.exists(), f"missing {ckpt}"

  num_envs = ENVS_PER_PUSH * len(PUSHES)
  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = num_envs
  apply_trained_actuation(env_cfg, ckpt)
  twist_cfg = env_cfg.commands["twist"]
  assert isinstance(twist_cfg, UniformVelocityCommandCfg)
  twist_cfg.rel_forward_envs = 0.0  # keep fixed commands fixed (no |vx| flip)
  agent_cfg = load_rl_cfg(TASK)
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE),
    clip_actions=agent_cfg.clip_actions,
  )
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=DEVICE)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=DEVICE)
  policy = runner.get_inference_policy(device=DEVICE)
  base = env.unwrapped
  robot = base.scene["robot"]

  dt = base.step_dt
  push_step = round(PUSH_AT_S / dt)
  window_steps = round(WINDOW_S / dt)
  avg_steps = round(RECOVERY_AVG_S / dt)
  dv = torch.tensor(PUSHES, device=DEVICE).repeat_interleave(ENVS_PER_PUSH)

  results: dict[str, dict[str, dict]] = {}
  for cmd in CMDS:
    twist_cfg.ranges.lin_vel_x = (cmd, cmd)
    vx_hist, done_hist = [], []
    with torch.inference_mode():
      obs = env.reset()
      obs = obs[0] if isinstance(obs, tuple) else obs
      for step in range(push_step + window_steps):
        if step == push_step:
          vel = robot.data.root_link_vel_w.clone()
          vel[:, 0] += dv
          robot.write_root_link_velocity_to_sim(vel)
        obs, _, dones, _ = env.step(policy(obs))
        vx_hist.append(robot.data.root_link_lin_vel_w[:, 0].clone())
        done_hist.append(dones.bool().clone())
    o = analyze(
      torch.stack(vx_hist),
      torch.stack(done_hist),
      cmd,
      push_step,
      window_steps,
      avg_steps,
      dt,
    )
    results[str(cmd)] = {}
    for i, push in enumerate(PUSHES):
      group = slice(i * ENVS_PER_PUSH, (i + 1) * ENVS_PER_PUSH)
      n = int(o["included"][group].sum())
      # A robot that fell before the push counts as a failure: it did not
      # survive the push. (Leaving it out let an empty group read 0% falls.)
      failed = o["fell"][group] | ~o["included"][group]
      rec_s = o["recovery_s"][group][o["recovered"][group]]
      results[str(cmd)][str(push)] = {
        "n": n,
        "fall_rate": float(failed.sum()) / ENVS_PER_PUSH,
        "recovered": float(o["recovered"][group].sum()) / ENVS_PER_PUSH,
        "median_recovery_s": float(rec_s.median()) if rec_s.numel() else None,
      }
  env.close()

  record = {
    **_run_info(run_dir),
    "run": run_dir.name,
    "iteration": iteration,
    "results": results,
  }
  out.write_text(json.dumps(record, indent=1))
  return record


def largest_survived(fall_rates: dict[float, dict[float, float]]) -> dict[str, float]:
  """{cmd: {push: fall rate}} -> the largest push size, per direction, that every
  command survives at MIN_SURVIVAL, counting outward from the smallest push."""
  out = {}
  for sign, label in ((1, "forward"), (-1, "backward")):
    best = 0.0
    for push in sorted(abs(p) for p in PUSHES if p * sign > 0):
      if all(1.0 - rates[sign * push] >= MIN_SURVIVAL for rates in fall_rates.values()):
        best = push
      else:
        break
    out[label] = best
  return out


def summary(name: str, iteration: int) -> None:
  runs = sorted(d for d in LOG_ROOT.iterdir() if name in d.name and d.is_dir())
  by_method: dict[str, list[dict]] = {}
  for d in runs:
    f = d / f"push_eval_{iteration}.json"
    if f.exists():
      r = json.loads(f.read_text())
      by_method.setdefault(r["method"], []).append(r)
    else:
      print(f"not evaluated: {d.name}")
  for method, records in sorted(by_method.items()):
    # Fall rate per command and push, averaged over seeds.
    rates = {
      float(c): {
        float(p): sum(r["results"][c][p]["fall_rate"] for r in records) / len(records)
        for p in records[0]["results"][c]
      }
      for c in records[0]["results"]
    }
    print(f"\n{method} ({len(records)} seeds): fall rate by command and push (m/s)")
    print("  cmd  " + " ".join(f"{p:+6.2f}" for p in PUSHES))
    for c, row in rates.items():
      print(f"  {c:+.1f} " + " ".join(f"{row[p]:6.0%}" for p in PUSHES))
    s = largest_survived(rates)
    print(
      f"  survives >= {MIN_SURVIVAL:.0%}: forward {s['forward']:g} m/s,"
      f" backward {s['backward']:g} m/s"
    )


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
    rates = {
      float(c): {float(p): v["fall_rate"] for p, v in row.items()}
      for c, row in r["results"].items()
    }
    print(f"{r['run']}: survives {largest_survived(rates)}")
  else:
    summary(args.name, args.iter)


if __name__ == "__main__":
  main()

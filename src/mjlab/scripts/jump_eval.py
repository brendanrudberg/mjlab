"""Evaluate a C1 jump policy on commanded jumps.

Usage:
  uv run src/mjlab/scripts/jump_eval.py <run_dir> [--iter N] [--envs 64]

For each forward speed and commanded height: 64 robots walk at the speed for
2 s, then all get one jump command (the teleop path, no random jumps) and run
until 1.0 s after touchdown or 2.5 s. Per setting:
  takeoff   share that left the ground within the takeoff window
  landed    share that touched down and did not fall in the next 1.0 s
  apex      mean apex above liftoff (m) and mean |apex - commanded|
  falls     share terminated between the trigger and the end
  vx_pre    mean vx over the 0.5 s before the trigger
  vx_post   mean vx over 0.3-1.0 s after touchdown
  vx_min    mean over robots of the lowest vx from trigger to the end
  com_apex  mean whole-robot centre-of-mass apex above the ground in flight (m)
  com_rise  mean com_apex minus the CoM height just before the trigger (m)
Heights are in the task's own terms (JumpCommandCfg.height_ref): rise of the
base above liftoff, or CoM apex above the ground for the JumpCom tasks.
Then walking only (no jump commands), 64 robots for 6 s per speed in WALK_SPEEDS,
stats over the last 4 s:
  err       mean |vx - command|
  swing_si  |mean left swing time - mean right| / mean swing time (0 = symmetric)
  balance   touchdowns min(L, R) / max(L, R)
  knee_load mean knee running RMS torque / 43 N*m rating
  knee      mean knee angle (rad)
  falls     share of robots that fell
Writes <run_dir>/jump_eval_<iter>.json.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.jump import FLIGHT, IDLE, LANDING, JumpCommand

TASK = "Mjlab-Velocity-Flat-C1-Jump"
DEVICE = "cuda:0"
SPEEDS = (-1.0, 0.0, 1.0, 2.0, 3.0)  # -1 added 2026-12-09 (user: -1..3 m/s)
WALK_SPEEDS = (-1.0, -0.5, 0.5, 1.0, 2.0)
HEIGHTS = {
  "base_liftoff": (0.10, 0.15, 0.20, 0.25),
  "com_ground": (0.75, 0.85, 0.95, 1.05),
}


def evaluate(run_dir: Path, it: int, envs: int, task: str = TASK) -> dict:
  env_cfg = load_env_cfg(task, play=True)
  env_cfg.scene.num_envs = envs
  twist = env_cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_forward_envs = 0.0
  agent_cfg = load_rl_cfg(task)
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE), clip_actions=agent_cfg.clip_actions
  )
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(
    env, asdict(agent_cfg), device=DEVICE
  )
  ckpt = run_dir / f"model_{it}.pt"
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=DEVICE)
  policy = runner.get_inference_policy(device=DEVICE)
  base = env.unwrapped
  robot = base.scene["robot"]
  term = base.command_manager.get_term("jump")
  assert isinstance(term, JumpCommand)
  term.manual_only = True
  dt = base.step_dt
  data = robot.data

  def com_z() -> torch.Tensor:
    return data.data.subtree_com[:, data.indexing.root_body_id, 2].clone()

  out = {}
  for vx in SPEEDS:
    twist.ranges.lin_vel_x = (vx, vx)
    for h in HEIGHTS[term.cfg.height_ref]:
      with torch.inference_mode():
        obs = env.reset()
        obs = obs[0] if isinstance(obs, tuple) else obs
        pre = []
        for k in range(int(2.0 / dt)):
          obs, _, _, _ = env.step(policy(obs))
          if k >= int(1.5 / dt):
            pre.append(robot.data.root_link_lin_vel_w[:, 0].clone())
        com_pre = com_z()
        com_apex = torch.full((envs,), float("-inf"), device=DEVICE)
        term.manual_trigger = h
        n = envs
        took = torch.zeros(n, dtype=torch.bool, device=DEVICE)
        touched = torch.zeros(n, dtype=torch.bool, device=DEVICE)
        fell = torch.zeros(n, dtype=torch.bool, device=DEVICE)
        apex = torch.full((n,), float("nan"), device=DEVICE)
        t_td = torch.full((n,), float("inf"), device=DEVICE)
        vx_min = torch.full((n,), float("inf"), device=DEVICE)
        post_sum = torch.zeros(n, device=DEVICE)
        post_n = torch.zeros(n, device=DEVICE)
        for k in range(int(2.5 / dt)):
          obs, _, dones, _ = env.step(policy(obs))
          t = (k + 1) * dt
          fell |= dones.bool() & ~fell & (t < t_td + 1.0)
          in_flight = (term.phase == FLIGHT) & ~fell
          com_apex = torch.where(in_flight, torch.maximum(com_apex, com_z()), com_apex)
          took |= term.phase == FLIGHT
          td = (term.phase == LANDING) & ~touched
          apex[td] = term.apex[td]
          t_td[td] = t
          touched |= td
          live = ~fell & (t < t_td + 1.0)
          v = robot.data.root_link_lin_vel_w[:, 0]
          vx_min = torch.where(live, torch.minimum(vx_min, v), vx_min)
          window = live & (t >= t_td + 0.3)
          post_sum += torch.where(window, v, 0.0)
          post_n += window.float()
          if bool((fell | (t >= t_td + 1.0) | ((term.phase == IDLE) & ~took)).all()):
            break
        landed = touched & ~fell
        ok = landed & (post_n > 0)
        vx_pre = float(torch.stack(pre).mean())
        out[f"{vx:g}/{h:g}"] = {
          "vx_cmd": vx,
          "height": h,
          "takeoff": float(took.float().mean()),
          "landed": float(landed.float().mean()),
          "falls": float(fell.float().mean()),
          "apex": float(apex[landed].mean()) if landed.any() else float("nan"),
          "apex_err": float((apex[landed] - h).abs().mean())
          if landed.any()
          else float("nan"),
          "vx_pre": vx_pre,
          "vx_post": float((post_sum[ok] / post_n[ok]).mean())
          if ok.any()
          else float("nan"),
          "vx_min": float(vx_min[landed].mean()) if landed.any() else float("nan"),
          "com_apex": float(com_apex[landed].mean()) if landed.any() else float("nan"),
          "com_rise": float((com_apex - com_pre)[landed].mean())
          if landed.any()
          else float("nan"),
        }
        r = out[f"{vx:g}/{h:g}"]
        print(
          f"vx {vx:3.1f} h {h:.2f}: takeoff {r['takeoff']:4.0%} landed"
          f" {r['landed']:4.0%} falls {r['falls']:4.0%} apex {r['apex']:.3f}"
          f" (err {r['apex_err']:.3f}) vx pre {r['vx_pre']:+.2f} post"
          f" {r['vx_post']:+.2f} min {r['vx_min']:+.2f} | CoM apex"
          f" {r['com_apex']:.3f} rise {r['com_rise']:.3f}"
        )
  out["walking"] = walking(env, policy, twist, term, envs)
  env.close()
  return out


def walk_only(run_dir: Path, it: int, envs: int, task: str) -> dict:
  """The walking section alone, for tasks without a jump command (e.g. the
  walking method comparison's runs), with the checkpoint's own actuation."""
  from mjlab.tasks.velocity.config.c1.checkpoint_actuation import (
    apply_trained_actuation,
  )

  ckpt = run_dir / f"model_{it}.pt"
  env_cfg = load_env_cfg(task, play=True)
  env_cfg.scene.num_envs = envs
  apply_trained_actuation(env_cfg, ckpt)
  twist = env_cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_forward_envs = 0.0
  agent_cfg = load_rl_cfg(task)
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE), clip_actions=agent_cfg.clip_actions
  )
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(
    env, asdict(agent_cfg), device=DEVICE
  )
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=DEVICE)
  policy = runner.get_inference_policy(device=DEVICE)
  out = walking(env, policy, twist, None, envs)
  env.close()
  return out


def walking(env, policy, twist, term, envs: int) -> dict:
  base = env.unwrapped
  robot = base.scene["robot"]
  feet = base.scene["feet_ground_contact"]
  names = list(robot.joint_names)
  knees = [i for i, n in enumerate(names) if "knee" in n]  # joint order
  # The overload model stores motors in actuator order (L hip, R hip, L knee,
  # R knee), not joint order (L hip, L knee, R hip, R knee). Fixed 2026-12-09:
  # earlier walking evals indexed it in joint order (right hip + right knee).
  knee_motors = [i for i, n in enumerate(robot.actuator_names) if "knee" in n]
  overload = base.event_manager.get_term_cfg("motor_overload").func
  dt = base.step_dt
  res = {}
  for vx in WALK_SPEEDS:
    twist.ranges.lin_vel_x = (vx, vx)
    with torch.inference_mode():
      obs = env.reset()
      obs = obs[0] if isinstance(obs, tuple) else obs
      err, kl, ka, falls = (
        [],
        [],
        [],
        torch.zeros(envs, dtype=torch.bool, device=DEVICE),
      )
      swings: tuple[list, list] = ([], [])
      for k in range(int(6.0 / dt)):
        obs, _, dones, _ = env.step(policy(obs))
        falls |= dones.bool()
        if k < int(2.0 / dt):
          continue
        err.append((robot.data.root_link_lin_vel_w[:, 0] - vx).abs()[~falls])
        load = torch.sqrt(overload.mean_sq) / 43.0
        kl.append(load[:, knee_motors].mean(1)[~falls])
        ka.append(robot.data.joint_pos[:, knees].mean(1)[~falls])
        td = feet.compute_first_contact(dt=dt) & ~falls[:, None]
        for f in (0, 1):
          swings[f].append(feet.data.last_air_time[td[:, f], f])
    sl, sr = torch.cat(swings[0]), torch.cat(swings[1])
    ml, mr = (
      float(sl.mean()) if sl.numel() else float("nan"),
      float(sr.mean()) if sr.numel() else float("nan"),
    )
    res[f"{vx:g}"] = {
      "err": float(torch.cat(err).mean()),
      "swing_si": abs(ml - mr) / max((ml + mr) / 2, 1e-6),
      "balance": min(sl.numel(), sr.numel()) / max(sl.numel(), sr.numel(), 1),
      "knee_load": float(torch.cat(kl).mean()),
      "knee": float(torch.cat(ka).mean()),
      "falls": float(falls.float().mean()),
    }
    r = res[f"{vx:g}"]
    print(
      f"walk vx {vx:+.1f}: err {r['err']:.3f} swing_si {r['swing_si']:.2f} balance"
      f" {r['balance']:.2f} knee load {r['knee_load']:.2f} knee {r['knee']:.2f} rad"
      f" falls {r['falls']:.0%}"
    )
  return res


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("run_dir", type=Path)
  p.add_argument("--iter", type=int, default=5000)
  p.add_argument("--envs", type=int, default=64)
  p.add_argument("--task", default=TASK)
  p.add_argument(
    "--walk-only",
    action="store_true",
    help="walking section only, for tasks without jumps; writes walk_eval_<iter>.json",
  )
  a = p.parse_args()
  if a.walk_only:
    res = walk_only(a.run_dir, a.iter, a.envs, a.task)
    path = a.run_dir / f"walk_eval_{a.iter}.json"
    path.write_text(
      json.dumps({"iter": a.iter, "task": a.task, "walking": res}, indent=1)
    )
    print(f"saved {path}")
    return
  res = evaluate(a.run_dir, a.iter, a.envs, a.task)
  path = a.run_dir / f"jump_eval_{a.iter}.json"
  path.write_text(
    json.dumps({"iter": a.iter, "task": a.task, "results": res}, indent=1)
  )
  print(f"saved {path}")


if __name__ == "__main__":
  main()

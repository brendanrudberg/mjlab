"""CaT constraint functions. Each returns a violation: > 0 means violated.

Ported from gepetto/constraints-as-terminations (constraints.py), adapted to
mjlab data names and a planar biped. Shapes are [B] or [B, k].
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions.actions import BaseAction
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor

_ROBOT = SceneEntityCfg("robot")
_FEET = SceneEntityCfg("robot", site_names=(".*_foot_contact",))


def _moving(
  env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return (torch.abs(command[:, 0]) > threshold).float()


# Safety (soft) ----------------------------------------------------------------


def joint_torque(env, limit: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.abs(asset.data.actuator_force) - limit


def joint_velocity(
  env, limit: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.abs(asset.data.joint_vel) - limit


def joint_acceleration(
  env, limit: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.abs(asset.data.joint_acc) - limit


def action_rate(env, limit: float) -> torch.Tensor:
  am = env.action_manager
  return torch.abs(am.action - am.prev_action) / env.step_dt - limit


def joint_target_rate(
  env, limit: float, action_name: str = "joint_pos"
) -> torch.Tensor:
  """How fast each joint's position target moves, in rad/s, beyond `limit`.

  The same quantity as action_rate, but scaled from policy units to radians so
  the limit can be a motor speed."""
  am = env.action_manager
  term = am.get_term(action_name)
  assert isinstance(term, BaseAction)
  return torch.abs(am.action - am.prev_action) * term.scale / env.step_dt - limit


def foot_slip(
  env,
  sensor_name: str,
  limit: float,
  max_slip: float | None = None,
  asset_cfg: SceneEntityCfg = _FEET,
) -> torch.Tensor:
  """Horizontal speed of a foot that is on the ground, above `limit` m/s.

  With `max_slip`, the violation saturates once the foot slides at `max_slip`
  m/s. CaT divides by the batch max, so uncapped, one robot skidding during a
  fall shrinks every ordinary slip's termination probability to near zero."""
  asset: Entity = env.scene[asset_cfg.name]
  contact: ContactSensor = env.scene[sensor_name]
  assert contact.data.found is not None
  in_contact = (contact.data.found > 0).float()  # [B, 2]
  foot_vx = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 0].abs()  # [B, 2]
  violation = foot_vx * in_contact - limit
  if max_slip is not None:
    violation = violation.clamp(max=max_slip - limit)
  return violation


def joint_range(env, limit: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """How far each selected joint is from the default pose, beyond `limit` rad."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  return torch.abs(q - q0) - limit


def joint_bounds(
  env, lower: float, upper: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """How far each selected joint is outside [lower, upper] rad."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  return torch.maximum(lower - q, q - upper)


def swing_clearance(
  env,
  sensor_name: str,
  min_height: float,
  swing_speed: float = 0.3,
  asset_cfg: SceneEntityCfg = _FEET,
) -> torch.Tensor:
  """A foot that is in the air and moving faster than `swing_speed`
  (mid-swing) must be at least `min_height` above flat ground."""
  asset: Entity = env.scene[asset_cfg.name]
  contact: ContactSensor = env.scene[sensor_name]
  assert contact.data.found is not None
  in_air = (contact.data.found == 0).float()  # [B, 2]
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, 2]
  foot_vx = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 0]  # [B, 2]
  swinging = (torch.abs(foot_vx) > swing_speed).float()
  return (min_height - foot_z) * in_air * swinging


# Safety (hard) ----------------------------------------------------------------


def upside_down(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return (asset.data.projected_gravity_b[:, 2] > 0.0).float()


# Style (soft) -----------------------------------------------------------------


def base_pitch(env, limit: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """|sin(pitch)| above limit. Planar version of CaT's base_orientation."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.abs(asset.data.projected_gravity_b[:, 0]) - limit


def swing_symmetry(
  env, sensor_name: str, command_name: str, limit: float, min_speed: float = 0.1
) -> torch.Tensor:
  """Left/right gait symmetry: |last swing time left - right| above `limit` s,
  while |commanded vx| >= min_speed and both feet have swung. Holds between
  touchdowns, so a limp is charged over the whole stride. [B]"""
  contact: ContactSensor = env.scene[sensor_name]
  assert contact.data.last_air_time is not None
  t = contact.data.last_air_time
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  active = (cmd[:, 0].abs() >= min_speed) & (t > 0).all(dim=1)
  return torch.where(active, (t[:, 0] - t[:, 1]).abs() - limit, -1.0)


def foot_force(env, sensor_name: str, limit: float) -> torch.Tensor:
  """Each foot's ground reaction force magnitude above `limit` N. [B, 2]"""
  contact: ContactSensor = env.scene[sensor_name]
  assert contact.data.force is not None
  return contact.data.force.norm(dim=-1) - limit


# Control barrier function forms (2026-12-09) --------------------------------
# For a safe set h(x) >= 0, the CBF condition dh/dt + alpha * h >= 0 lets the
# state approach the boundary no faster than exponentially, with rate alpha.
# These return its violation -(dh/dt + alpha * h): > 0 when the state is moving
# toward the boundary too fast, even while still inside it. As alpha -> inf the
# condition reduces to h >= 0, the crossing constraint above (CaT's c_max
# normalization removes the scale). dh/dt is analytic from the state's
# velocities, so no previous-step state is kept.


def base_pitch_cbf(
  env, limit: float, alpha: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """CBF form of base_pitch: h = limit - |g_x|, g = gravity in the base frame
  (g_x = sin(pitch)); dg/dt = g x omega_b for constant world gravity."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  gx = g[:, 0]
  gx_dot = torch.linalg.cross(g, asset.data.root_link_ang_vel_b, dim=-1)[:, 0]
  h = limit - torch.abs(gx)
  h_dot = -torch.sign(gx) * gx_dot
  return -(h_dot + alpha * h)


def joint_bounds_cbf(
  env, lower: float, upper: float, alpha: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """CBF form of joint_bounds, one barrier per side: h = q - lower and
  h = upper - q. Shape [B, 2k]."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
  below = -(qd + alpha * (q - lower))
  above = -(-qd + alpha * (upper - q))
  return torch.cat([below, above], dim=1)


# Gait (soft) ------------------------------------------------------------------


def n_foot_contact(
  env,
  sensor_name: str,
  number_of_desired_feet: int,
  command_name: str = "twist",
  min_command: float = 0.1,
  force_threshold: float = 1.0,
) -> torch.Tensor:
  """|feet in contact - desired|. A foot counts as down if its contact force
  exceeded force_threshold in any substep of the last policy step (debounced,
  as in Bolt), so contact chatter doesn't read as lift-off."""
  contact: ContactSensor = env.scene[sensor_name]
  assert contact.data.force_history is not None  # needs history_length > 0
  force = torch.norm(contact.data.force_history, dim=-1)  # [B, 2, H]
  in_contact = (force > force_threshold).any(dim=-1)  # [B, 2]
  n = in_contact.sum(dim=1).float()
  return torch.abs(n - number_of_desired_feet) * _moving(env, command_name, min_command)


def air_time_min(
  env,
  sensor_name: str,
  limit: float,
  command_name: str = "twist",
  min_command: float = 0.1,
) -> torch.Tensor:
  """At touchdown: how far the swing fell short of `limit` seconds."""
  contact: ContactSensor = env.scene[sensor_name]
  assert contact.data.last_air_time is not None
  touchdown = contact.compute_first_contact(dt=env.step_dt).float()  # [B, 2]
  short = limit - contact.data.last_air_time
  return short * touchdown * _moving(env, command_name, min_command).unsqueeze(1)


def air_time_max(env, sensor_name: str, limit: float) -> torch.Tensor:
  """A foot held in the air longer than `limit` seconds. Not in CaT; closes the
  raised-foot shuffle, which satisfies single contact and min air time.

  The violation saturates at `limit` (a foot up for 2 * limit or longer). CaT
  divides by the batch max, so an unbounded violation lets one env holding a
  foot up for many seconds shrink everyone else's termination probability to
  near zero, which is how a one-legged hop survived this constraint."""
  contact: ContactSensor = env.scene[sensor_name]
  assert contact.data.current_air_time is not None
  return (contact.data.current_air_time - limit).clamp(max=limit)


class StanceTimeMax:
  """A foot that sits still on the ground longer than `limit` s while commanded
  to move. 'Still' is measured by position, not contact, so contact chatter
  can't reset the timer."""

  def __init__(self):
    # [B, 2] position where each foot last settled.
    self.anchor_x: torch.Tensor | None = None
    # [B, 2] seconds each foot has stayed within move_tol.
    self.still_t: torch.Tensor | None = None

  def __call__(
    self,
    env,
    limit: float,
    move_tol: float = 0.02,
    ground_tol: float = 0.02,
    command_name: str = "twist",
    min_command: float = 0.1,
    asset_cfg: SceneEntityCfg = _FEET,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    pos = asset.data.site_pos_w[:, asset_cfg.site_ids]  # [B, 2, 3]
    foot_x, foot_z = pos[..., 0], pos[..., 2]
    if self.anchor_x is None or self.still_t is None:
      self.anchor_x = foot_x.clone()
      self.still_t = torch.zeros_like(foot_x)

    # New episodes: restart from the current foot positions.
    new_ep = (env.episode_length_buf == 0).unsqueeze(1)
    self.anchor_x = torch.where(new_ep, foot_x, self.anchor_x)
    self.still_t = torch.where(new_ep, torch.zeros_like(self.still_t), self.still_t)

    on_ground = foot_z < ground_tol
    moved = torch.abs(foot_x - self.anchor_x) > move_tol
    restart = moved | ~on_ground
    self.anchor_x = torch.where(restart, foot_x, self.anchor_x)
    self.still_t = torch.where(
      restart, torch.zeros_like(self.still_t), self.still_t + env.step_dt
    )
    return (self.still_t - limit) * _moving(env, command_name, min_command).unsqueeze(1)

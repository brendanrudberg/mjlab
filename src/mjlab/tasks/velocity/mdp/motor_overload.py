"""Motor overload protection, modeled as part of the hardware.

A motor's continuous (rated) torque bounds its sustained RMS torque, not its
instantaneous torque: short peaks above it are fine, sustained load overheats
the windings. Motor drivers protect against this by tracking a running average
of current^2 and cutting the current limit back to the continuous rating while
that average is too high.

MotorOverload does the same in simulation. Every step it updates each motor's
running mean of torque^2 (time constant `window`), and while sqrt(mean) exceeds
`rated_torque` it lowers that motor's torque cap (actuator_forcerange) to
`rated_torque`; once the average cools below the rating the default cap returns.
Every task that shares the env config gets the same protection, so it constrains
all training methods identically. motor_load exposes the running RMS to the
policy, as a real driver's measured current would.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


class MotorOverload:
  """Event term (mode="step"): per-motor overload cut-back."""

  # Tells the event manager to allocate a per-env copy of the torque caps.
  model_fields = ("actuator_forcerange",)

  def __init__(self, cfg: Any, env: ManagerBasedRlEnv):
    self.entity_name: str = cfg.params.get("entity_name", "robot")
    entity: Entity = env.scene[self.entity_name]
    self.ctrl_ids = entity.indexing.ctrl_ids
    num_motors = len(self.ctrl_ids)
    self.default_range = env.sim.get_default_field("actuator_forcerange")[
      self.ctrl_ids
    ].clone()  # [M, 2]
    self.mean_sq = torch.zeros(env.num_envs, num_motors, device=env.device)
    self.cut_back = torch.zeros(
      env.num_envs, num_motors, dtype=torch.bool, device=env.device
    )
    self._env = env

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    rated_torque: float,
    window: float = 2.0,
    entity_name: str = "robot",
  ) -> None:
    del env_ids, entity_name  # applies to every env; entity bound in __init__
    entity: Entity = env.scene[self.entity_name]
    torque = entity.data.actuator_force  # delivered torque, [B, M]
    alpha = min(env.step_dt / window, 1.0)
    self.mean_sq = (1.0 - alpha) * self.mean_sq + alpha * torch.square(torque)
    self.cut_back = torch.sqrt(self.mean_sq) > rated_torque
    rated = torch.full_like(self.mean_sq, rated_torque)
    upper = torch.where(self.cut_back, rated, self.default_range[:, 1])
    lower = torch.where(self.cut_back, -rated, self.default_range[:, 0])
    forcerange = env.sim.model.actuator_forcerange
    forcerange[:, self.ctrl_ids, 0] = lower
    forcerange[:, self.ctrl_ids, 1] = upper

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """A new episode starts with cool motors and the default caps."""
    if env_ids is None:
      env_ids = slice(None)
    self.mean_sq[env_ids] = 0.0
    self.cut_back[env_ids] = False
    forcerange = self._env.sim.model.actuator_forcerange
    if isinstance(env_ids, slice):
      forcerange[env_ids, self.ctrl_ids] = self.default_range
    else:
      forcerange[env_ids[:, None], self.ctrl_ids] = self.default_range


def motor_load(
  env: ManagerBasedRlEnv,
  rated_torque: float,
  event_name: str = "motor_overload",
) -> torch.Tensor:
  """Observation: each motor's running RMS torque over its rated torque.
  Above 1 the motor is cut back to the rating."""
  overload = env.event_manager.get_term_cfg(event_name).func
  assert isinstance(overload, MotorOverload)
  return torch.sqrt(overload.mean_sq) / rated_torque

"""Commanded jumps for the planar C1 (2026-12-09).

A jump command asks for one jump whose base apex rises `height` m above the
base height at liftoff, while the velocity command keeps running (the robot
should hold its forward speed through takeoff, flight and landing).

The command term owns the jump state machine; it advances once per step after
rewards are computed (mjlab's step order), so the rewards read the state and
events of the previous update, one step after they happen:

  IDLE --trigger--> ARMED --both feet off--> FLIGHT --a foot down--> LANDING
   ^                  | no liftoff within max_takeoff_s                |
   +------------------+------------------- landing_s after touchdown --+

Height above liftoff is ballistic: apex - z_liftoff = v_z^2 / 2g at liftoff, so
the policy decides the height at takeoff. The landing reward pays a graded
score at touchdown; the shaping term adds gamma * Phi(s') - Phi(s) with Phi the
same score of the apex predicted from the current state (Ng et al. 1999), which
gives dense feedback during push-off without changing the optimal policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  import viser

  from mjlab.entity import Entity
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.sensor import ContactSensor

G = 9.81
IDLE, ARMED, FLIGHT, LANDING = 0, 1, 2, 3


class JumpCommand(CommandTerm):
  """Command (jumping, height, time since trigger), zero while idle."""

  cfg: JumpCommandCfg

  def __init__(self, cfg: JumpCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.feet: ContactSensor = env.scene[cfg.sensor_name]
    n, dev = self.num_envs, self.device
    self.phase = torch.zeros(n, dtype=torch.long, device=dev)
    self.height = torch.zeros(n, device=dev)
    self.t = torch.zeros(n, device=dev)  # since trigger
    self.t_landed = torch.zeros(n, device=dev)  # since touchdown
    self.z_lift = torch.zeros(n, device=dev)
    self.t_flight = torch.zeros(n, device=dev)  # since liftoff
    self.t_takeoff = torch.zeros(n, device=dev)  # trigger to liftoff
    self.t_since_land = torch.full((n,), 1e6, device=dev)  # last touchdown
    self.apex = torch.zeros(n, device=dev)  # see JumpCommandCfg.height_ref
    # Touchdown score, set by the update and consumed by jump_landing.
    self.landing_score = torch.zeros(n, device=dev)
    self.landing_pending = torch.zeros(n, dtype=torch.bool, device=dev)
    self._command = torch.zeros(n, 3, device=dev)
    for k in ("triggered", "lifted_off", "landed", "apex_error"):
      self.metrics[k] = torch.zeros(n, device=dev)
    # Teleop (play.py): a height in m triggers a jump on every idle robot at
    # the next update; manual_only stops the random triggers.
    self.manual_trigger: float | None = None
    self.manual_only = False

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def height_limits(self) -> tuple[float, float]:
    """Lowest and highest height this term can command (range and stages)."""
    lows = [self.cfg.height_range[0], *(lo for _, lo, _ in self.cfg.height_stages)]
    highs = [self.cfg.height_range[1], *(hi for _, _, hi in self.cfg.height_stages)]
    return min(lows), max(highs)

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Viser controls: a height slider, a Jump button (every idle robot jumps
    at that height) and a Random jumps checkbox (off once you jump by hand)."""
    lo, hi = self.height_limits()
    with server.gui.add_folder(name.capitalize()):
      random_jumps = server.gui.add_checkbox(
        "Random jumps", initial_value=not self.manual_only
      )
      height = server.gui.add_slider(
        "Height (m)",
        min=lo,
        max=hi,
        step=0.01,
        initial_value=round((lo + hi) / 2, 2),
      )
      button = server.gui.add_button("Jump")

    @random_jumps.on_update
    def _(_ev) -> None:
      self.manual_only = not random_jumps.value

    @button.on_click
    def _(_ev) -> None:
      random_jumps.value = False
      self.manual_only = True
      self.manual_trigger = float(height.value)

  @property
  def jumping(self) -> torch.Tensor:
    return self.phase != IDLE

  @property
  def airborne_window(self) -> torch.Tensor:
    """Liftoff to landing_s after touchdown (FLIGHT or LANDING)."""
    return (self.phase == FLIGHT) | (self.phase == LANDING)

  @property
  def jump_or_recovery(self) -> torch.Tensor:
    """Trigger to recovery_s after touchdown."""
    return self.jumping | (self.t_since_land < self.cfg.recovery_s)

  def score(self, apex_rise: torch.Tensor) -> torch.Tensor:
    return torch.exp(-torch.square(apex_rise - self.height) / self.cfg.std**2)

  def height_state(self) -> tuple[torch.Tensor, torch.Tensor]:
    """(z, v_z) of the tracked point: the base link, or the whole robot's
    centre of mass (subtree_com of the root; velocity mass-weighted)."""
    d = self.robot.data
    if self.cfg.height_ref == "base_liftoff":
      return d.root_link_pos_w[:, 2], d.root_link_lin_vel_w[:, 2]
    com = d.data.subtree_com[:, d.indexing.root_body_id]
    m = d.model.body_mass[..., d.indexing.body_ids]
    vz = (m * d.body_com_lin_vel_w[..., 2]).sum(-1) / m.sum(-1)
    return com[:, 2], vz

  def apex_measure(self, z: torch.Tensor) -> torch.Tensor:
    """What the command's height refers to, at height z of the tracked point."""
    if self.cfg.height_ref == "base_liftoff":
      return z - self.z_lift
    return z

  def predicted_rise(self) -> torch.Tensor:
    """The apex measure predicted from the current state (ballistic). For
    base_liftoff before liftoff, the reference is the current base height."""
    z, vz = self.height_state()
    up = vz.clamp(min=0.0).square() / (2.0 * G)
    if self.cfg.height_ref == "com_ground":
      return z + up
    above = torch.where(self.phase == FLIGHT, z - self.z_lift, torch.zeros_like(z))
    return above + up

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    assert isinstance(env_ids, torch.Tensor)
    self.phase[env_ids] = IDLE
    self.landing_pending[env_ids] = False
    self.t_since_land[env_ids] = 1e6
    self.t[env_ids] = 0.0
    out = super().reset(env_ids)
    self._write_command()
    return out

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Timer expiry: trigger a jump on idle, settled robots once jumps are on.
    if self.manual_only or self._env.common_step_counter < self.cfg.start_step:
      return
    settled = self._env.episode_length_buf[env_ids] * self._env.step_dt
    ids = env_ids[(self.phase[env_ids] == IDLE) & (settled >= self.cfg.settle_s)]
    self._trigger(
      ids, torch.empty(len(ids), device=self.device).uniform_(*self.current_range())
    )

  def current_range(self) -> tuple[float, float]:
    """height_range, or the last height stage reached (curriculum)."""
    rng = self.cfg.height_range
    for step, lo, hi in self.cfg.height_stages:
      if self._env.common_step_counter >= step:
        rng = (lo, hi)
    return rng

  def _trigger(self, ids: torch.Tensor, heights: torch.Tensor) -> None:
    self.phase[ids] = ARMED
    self.height[ids] = heights
    self.t[ids] = 0.0
    self.metrics["triggered"][ids] += 1.0

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:  # reset path: state already cleared in reset()
      self._write_command()
      return
    if self.manual_trigger is not None:
      idle = (self.phase == IDLE).nonzero().flatten()
      self._trigger(
        idle, torch.full((len(idle),), self.manual_trigger, device=self.device)
      )
      self.manual_trigger = None
    dt = self._env.step_dt
    assert self.feet.data.found is not None
    airborne = (self.feet.data.found == 0).all(dim=1)
    z, vz = self.height_state()
    vz = vz.clamp(min=0.0)
    self.t += dt

    armed = self.phase == ARMED
    lift = armed & airborne & (vz.square() / (2.0 * G) >= self.cfg.min_rise)
    self.z_lift[lift] = z[lift]
    self.apex[lift] = self.apex_measure(z)[lift]
    self.t_flight += dt
    self.t_flight[lift] = 0.0
    self.t_takeoff[lift] = self.t[lift]
    self.phase[lift] = FLIGHT
    self.metrics["lifted_off"][lift] += 1.0
    self.phase[armed & ~airborne & (self.t > self.cfg.max_takeoff_s)] = IDLE

    flight = self.phase == FLIGHT
    self.apex = torch.where(
      flight, torch.maximum(self.apex, self.apex_measure(z)), self.apex
    )
    touch = flight & ~airborne & ~lift
    score = self.score(self.apex)
    if self.cfg.early_tau is not None:
      score = score * torch.exp(-self.t_takeoff / self.cfg.early_tau)
    self.landing_score[touch] = score[touch]
    self.t_since_land += dt
    self.t_since_land[touch] = 0.0
    self.landing_pending |= touch
    self.metrics["landed"][touch] += 1.0
    self.metrics["apex_error"][touch] += (self.apex - self.height).abs()[touch]
    self.t_landed[touch] = 0.0
    self.phase[touch] = LANDING

    landing = (self.phase == LANDING) & ~touch
    self.t_landed[landing] += dt
    self.phase[landing & (self.t_landed >= self.cfg.landing_s)] = IDLE
    self._write_command()

  def _write_command(self) -> None:
    on = self.jumping.float()
    self._command[:, 0] = on
    self._command[:, 1] = self.height * on
    self._command[:, 2] = self.t.clamp(max=self.cfg.max_takeoff_s + 1.0) * on

  def _update_metrics(self) -> None:
    pass


@dataclass(kw_only=True)
class JumpCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  sensor_name: str = "feet_ground_contact"
  height_range: tuple[float, float] = (0.05, 0.25)
  """Commanded apex (m), in the terms of height_ref."""
  height_ref: Literal["base_liftoff", "com_ground"] = "base_liftoff"
  """base_liftoff: base apex minus the base height at liftoff (the first
  definition; leg motion in flight moves the base relative to the CoM, so it
  can be inflated). com_ground: the whole robot's centre-of-mass apex above
  the ground (z = 0 on the flat plane), purely ballistic in flight."""
  std: float = 0.05
  """Width of the landing score exp(-(apex - height)^2 / std^2) (m)."""
  max_takeoff_s: float = 0.8
  """Time to leave the ground after the trigger before the jump is dropped."""
  landing_s: float = 0.3
  """Time after touchdown still counted as part of the jump."""
  settle_s: float = 1.0
  """No triggers in the first seconds of an episode."""
  start_step: int = 0
  """No triggers before this env step (lets walking come first)."""
  height_stages: tuple[tuple[int, float, float], ...] = ()
  """Curriculum (env step, low, high): from each step on, heights are drawn
  from (low, high) instead of height_range. Empty: always height_range."""
  recovery_s: float = 1.0
  """Time after touchdown counted as recovery (jump_or_recovery)."""
  early_tau: float | None = None
  """If set, the landing score is multiplied by exp(-t_takeoff / early_tau),
  t_takeoff the time from trigger to liftoff: a small incentive not to dawdle
  in a flexible takeoff window."""
  min_rise: float = 0.0
  """A flight counts as the jump's liftoff only if its predicted rise
  v_z^2 / 2g is at least this (m); smaller flights (running strides) leave
  the jump armed."""

  def build(self, env: ManagerBasedRlEnv) -> JumpCommand:
    return JumpCommand(self, env)


def _jump(env: ManagerBasedRlEnv, command_name: str) -> JumpCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, JumpCommand)
  return term


def jump_landing(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """The landing score exp(-(apex - height)^2 / std^2), once, at touchdown."""
  term = _jump(env, command_name)
  out = torch.where(term.landing_pending, term.landing_score, 0.0)
  term.landing_pending[:] = False
  return out


class jump_shaping:
  """Potential-based shaping gamma * Phi(s') - Phi(s), Phi = the landing score
  of the apex predicted from the current state while armed or in flight, 0
  otherwise (Ng, Harada and Russell 1999: leaves the optimal policy unchanged
  for the agent's own gamma)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.prev = torch.zeros(env.num_envs, device=env.device)

  def __call__(
    self, env: ManagerBasedRlEnv, command_name: str, gamma: float
  ) -> torch.Tensor:
    term = _jump(env, command_name)
    live = (term.phase == ARMED) | (term.phase == FLIGHT)
    # Phi = 0 on terminal states, so a fall mid-jump pays the shaping back
    # (time-outs are bootstrapped, not terminal).
    live &= ~env.reset_terminated
    phi = torch.where(live, term.score(term.predicted_rise()), 0.0)
    out = gamma * phi - self.prev
    self.prev = phi
    return out

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.prev[slice(None) if env_ids is None else env_ids] = 0.0


def jump_parabola(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """In flight: exp(-(z - z_ref)^2 / std^2), z_ref the ballistic path from the
  liftoff height that peaks at the commanded height, z_lift + v0 t - g t^2 / 2
  with v0 = sqrt(2 g h). Zero outside flight. The phase lags one step (see the
  module docstring), so t is the time since liftoff plus one step."""
  term = _jump(env, command_name)
  t = term.t_flight + env.step_dt
  rise = term.height
  if term.cfg.height_ref == "com_ground":
    rise = (term.height - term.z_lift).clamp(min=0.0)
  v0 = torch.sqrt(2.0 * G * rise)
  z_ref = term.z_lift + v0 * t - 0.5 * G * t.square()
  z, _ = term.height_state()
  out = torch.exp(-torch.square(z - z_ref) / std**2)
  return torch.where(term.phase == FLIGHT, out, 0.0)


def jump_phase(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """One-hot (armed, flight, landing), for the critic."""
  phase = _jump(env, command_name).phase
  return torch.stack([phase == p for p in (ARMED, FLIGHT, LANDING)], dim=1).float()


def not_jumping(env: ManagerBasedRlEnv, command_name: str = "jump") -> torch.Tensor:
  """Gate for walking-only constraints: True outside the jump window."""
  return ~_jump(env, command_name).jumping


def jumping(env: ManagerBasedRlEnv, command_name: str = "jump") -> torch.Tensor:
  """Gate for jump-only constraints: True inside the jump window."""
  return _jump(env, command_name).jumping


def not_airborne_jump(
  env: ManagerBasedRlEnv, command_name: str = "jump"
) -> torch.Tensor:
  """Gate for walking-only constraints, narrow form: True except from liftoff
  to landing_s after touchdown (they stay on while preparing to take off)."""
  return ~_jump(env, command_name).airborne_window


def jump_recovery(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """1 from the trigger to recovery_s after touchdown, else 0 (critic obs;
  the mirror-symmetry loss is switched off on these samples)."""
  return _jump(env, command_name).jump_or_recovery.float()[:, None]


def walking_only(env: ManagerBasedRlEnv, command_name: str = "jump") -> torch.Tensor:
  """Gate: True outside a jump and its recovery (trigger to recovery_s after
  touchdown)."""
  return ~_jump(env, command_name).jump_or_recovery


def knee_heat(
  env: ManagerBasedRlEnv,
  rated_torque: float,
  fast_speed: float,
  command_name: str = "twist",
  jump_command: str = "jump",
) -> torch.Tensor:
  """Knee motor heat, sum over knees of (torque / rated)^2 (copper loss goes
  with torque^2), scaled by max(0, 1 - |commanded vx| / fast_speed): full at
  standstill, zero from fast_speed up. Zero during a jump and its recovery.
  Use with a negative weight."""
  robot = env.scene["robot"]
  knees = [i for i, n in enumerate(robot.actuator_names) if "knee" in n]
  tau = robot.data.actuator_force[:, knees] / rated_torque
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  scale = (1.0 - cmd[:, 0].abs() / fast_speed).clamp(min=0.0)
  walking = ~_jump(env, jump_command).jump_or_recovery
  return tau.square().sum(dim=1) * scale * walking.float()


def motor_heat(
  env: ManagerBasedRlEnv,
  rated_torque: float,
  fast_speed: float,
  command_name: str = "twist",
  jump_command: str = "jump",
) -> torch.Tensor:
  """Motor heat over all motors, sum of (torque / rated)^2, scaled by
  max(0, 1 - |commanded vx| / fast_speed); zero during a jump and its recovery.
  Replaces knee_heat, which moved the load from the knees to the hips instead of
  reducing it. Use with a negative weight."""
  robot = env.scene["robot"]
  tau = robot.data.actuator_force / rated_torque
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  scale = (1.0 - cmd[:, 0].abs() / fast_speed).clamp(min=0.0)
  walking = ~_jump(env, jump_command).jump_or_recovery
  return tau.square().sum(dim=1) * scale * walking.float()

"""The C1 jump task: what it adds to CaP, and the jump state machine."""

from types import SimpleNamespace

import pytest
import torch
import yaml

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.tasks.registry import load_env_cfg, load_runner_cls
from mjlab.tasks.velocity.config.c1 import (
  C1_JUMP_CONSTRAINTS,
  C1_SOFT_CONSTRAINTS,
  JUMP_GATED,
  PENALTY_WEIGHT,
)
from mjlab.tasks.velocity.mdp import jump

JUMP_TERMS = {
  "commands": {"jump"},
  "rewards": {"jump_landing", "jump_shaping"},
}


def test_jump_task_is_cap_plus_the_jump_terms():
  j = load_env_cfg("Mjlab-Velocity-Flat-C1-Jump")
  base = load_env_cfg("Mjlab-Velocity-Flat-C1-Penalized")
  for attr, names in JUMP_TERMS.items():
    assert set(getattr(j, attr)) - set(getattr(base, attr)) == names
    for k in names:
      del getattr(j, attr)[k]
  assert set(j.observations["critic"].terms) - set(
    base.observations["critic"].terms
  ) == {
    "jump_command",
    "jump_phase",
  }
  assert set(j.observations["actor"].terms) - set(base.observations["actor"].terms) == {
    "jump_command"
  }
  for group in ("actor", "critic"):
    for k in ("jump_command", "jump_phase"):
      j.observations[group].terms.pop(k, None)
  assert yaml.dump(j) == yaml.dump(base)
  runner = load_runner_cls("Mjlab-Velocity-Flat-C1-Jump")
  assert runner is not None and runner.PENALTY_WEIGHT == PENALTY_WEIGHT  # type: ignore[attr-defined]
  assert C1_JUMP_CONSTRAINTS.keys() == C1_SOFT_CONSTRAINTS.keys()
  for k, c in C1_JUMP_CONSTRAINTS.items():
    assert (c.gate is jump.not_jumping) == (k in JUMP_GATED)
    assert c.func is C1_SOFT_CONSTRAINTS[k].func


def _fake_env(n=1):
  data = SimpleNamespace(
    root_link_pos_w=torch.tensor([[0.0, 0.0, 0.85]] * n),
    root_link_lin_vel_w=torch.zeros(n, 3),
  )
  feet = SimpleNamespace(data=SimpleNamespace(found=torch.ones(n, 2)))
  env = SimpleNamespace(
    num_envs=n,
    device="cpu",
    step_dt=0.02,
    common_step_counter=10**6,
    episode_length_buf=torch.full((n,), 1000),
    scene={"robot": SimpleNamespace(data=data), "feet_ground_contact": feet},
  )
  return env, data, feet


def test_state_machine_scores_the_apex_at_touchdown():
  env, data, feet = _fake_env()
  cfg = jump.JumpCommandCfg(resampling_time_range=(100.0, 100.0))
  term = jump.JumpCommand(cfg, env)
  env.command_manager = SimpleNamespace(get_term=lambda name: term)
  term._trigger(torch.tensor([0]), torch.tensor([0.2]))
  term._update_command(None)
  assert term.phase[0] == jump.ARMED and term.command[0, 0] == 1.0
  # Liftoff at z = 0.85 with v_z = 2 m/s: predicted apex rise 2^2 / 2g = 0.204.
  feet.data.found[:] = 0
  data.root_link_lin_vel_w[0, 2] = 2.0
  term._update_command(None)
  assert term.phase[0] == jump.FLIGHT
  assert abs(term.predicted_rise()[0] - 0.204) < 1e-3
  data.root_link_pos_w[0, 2] = 1.05  # apex: 0.20 above liftoff
  data.root_link_lin_vel_w[0, 2] = 0.0
  term._update_command(None)
  data.root_link_pos_w[0, 2] = 0.85
  feet.data.found[0, 0] = 1
  term._update_command(None)
  assert term.phase[0] == jump.LANDING
  score = jump.jump_landing(env, "jump")
  assert abs(score[0] - 1.0) < 1e-3  # apex 0.20 = commanded 0.20
  assert jump.jump_landing(env, "jump")[0] == 0.0  # paid once
  for _ in range(int(cfg.landing_s / env.step_dt) + 1):
    term._update_command(None)
  assert term.phase[0] == jump.IDLE and term.command[0].abs().sum() == 0.0


def test_no_liftoff_drops_the_jump():
  env, _, _ = _fake_env()
  cfg = jump.JumpCommandCfg(resampling_time_range=(100.0, 100.0))
  term = jump.JumpCommand(cfg, env)
  term._trigger(torch.tensor([0]), torch.tensor([0.1]))
  for _ in range(int(cfg.max_takeoff_s / env.step_dt) + 2):
    term._update_command(None)
  assert term.phase[0] == jump.IDLE


def test_jump_variants_change_one_thing_each():
  from mjlab.tasks.velocity.config.c1 import C1_JUMP_LAND_CONSTRAINTS
  from mjlab.tasks.velocity.mdp import constraints as cstr

  base = load_env_cfg("Mjlab-Velocity-Flat-C1-Jump")
  noshape = load_env_cfg("Mjlab-Velocity-Flat-C1-Jump-NoShape")
  parab = load_env_cfg("Mjlab-Velocity-Flat-C1-Jump-Parabola")
  land = load_env_cfg("Mjlab-Velocity-Flat-C1-Jump-Land")
  minrise = load_env_cfg("Mjlab-Velocity-Flat-C1-Jump-MinRise")
  assert minrise.commands["jump"].min_rise == 0.03  # type: ignore[attr-defined]
  minrise.commands["jump"].min_rise = 0.0  # type: ignore[attr-defined]
  assert yaml.dump(minrise) == yaml.dump(base)
  assert set(base.rewards) - set(noshape.rewards) == {"jump_shaping"}
  assert set(parab.rewards) - set(noshape.rewards) == {"jump_parabola"}
  assert yaml.dump(land) == yaml.dump(base)
  for v in (noshape, parab):
    v.rewards = base.rewards
    assert yaml.dump(v) == yaml.dump(base)
  extra = set(C1_JUMP_LAND_CONSTRAINTS) - set(C1_JUMP_CONSTRAINTS)
  assert extra == {"landing_force"}
  c = C1_JUMP_LAND_CONSTRAINTS["landing_force"]
  assert c.func is cstr.foot_force and c.gate is jump.jumping
  assert abs(c.params["limit"] - 3 * 18.6 * 9.81) < 1e-6


def test_parabola_reward_peaks_on_the_commanded_path():
  env, data, feet = _fake_env()
  term = jump.JumpCommand(
    jump.JumpCommandCfg(resampling_time_range=(100.0, 100.0)),
    env,
  )
  env.command_manager = SimpleNamespace(get_term=lambda name: term)
  term._trigger(torch.tensor([0]), torch.tensor([0.2]))
  feet.data.found[:] = 0
  term._update_command(None)  # liftoff at z = 0.85
  t = env.step_dt
  v0 = (2 * 9.81 * 0.2) ** 0.5
  data.root_link_pos_w[0, 2] = 0.85 + v0 * t - 0.5 * 9.81 * t * t
  on = jump.jump_parabola(env, "jump", std=0.05)
  data.root_link_pos_w[0, 2] -= 0.05
  off = jump.jump_parabola(env, "jump", std=0.05)
  assert abs(on[0] - 1.0) < 1e-4 and abs(off[0] - torch.exp(torch.tensor(-1.0))) < 1e-3


def test_min_rise_ignores_small_flights():
  env, data, feet = _fake_env()
  term = jump.JumpCommand(
    jump.JumpCommandCfg(resampling_time_range=(100.0, 100.0), min_rise=0.03), env
  )
  term._trigger(torch.tensor([0]), torch.tensor([0.2]))
  feet.data.found[:] = 0
  data.root_link_lin_vel_w[0, 2] = 0.5  # rise 0.013 m: a stride, not the jump
  term._update_command(None)
  assert term.phase[0] == jump.ARMED
  data.root_link_lin_vel_w[0, 2] = 1.0  # rise 0.051 m
  term._update_command(None)
  assert term.phase[0] == jump.FLIGHT


@pytest.mark.parametrize("v", ["", "-NoShape", "-Parabola", "-Land", "-MinRise"])
def test_com_tasks_change_only_the_height_definition(v):
  com = load_env_cfg(f"Mjlab-Velocity-Flat-C1-JumpCom{v}")
  old = load_env_cfg(f"Mjlab-Velocity-Flat-C1-Jump{v}")
  cmd = com.commands["jump"]
  assert isinstance(cmd, jump.JumpCommandCfg)
  assert cmd.height_ref == "com_ground" and cmd.height_range == (0.70, 0.90)
  cmd.height_ref, cmd.height_range = "base_liftoff", (0.05, 0.25)
  assert yaml.dump(com) == yaml.dump(old)
  new_r = load_runner_cls(f"Mjlab-Velocity-Flat-C1-JumpCom{v}")
  old_r = load_runner_cls(f"Mjlab-Velocity-Flat-C1-Jump{v}")
  assert new_r is not None and old_r is not None
  assert new_r.PENALTY_WEIGHT == old_r.PENALTY_WEIGHT  # type: ignore[attr-defined]


def _fake_obs_env(names):
  om = SimpleNamespace(
    active_terms={
      "actor": ["base_lin_vel", "joint_pos", "actions"],
      "critic": ["joint_vel", "foot_contact_forces", "jump_recovery"],
    },
    group_obs_term_dim={"actor": [(3,), (4,), (4,)], "critic": [(4,), (6,), (1,)]},
  )
  base = SimpleNamespace(
    scene={"robot": SimpleNamespace(joint_names=names)},
    observation_manager=om,
    device="cpu",
  )
  return SimpleNamespace(unwrapped=base)


def test_mirror_swaps_legs_and_skips_jump_samples():
  from tensordict import TensorDict

  from mjlab.tasks.velocity.config.c1 import symmetry

  symmetry._cache.clear()
  env = _fake_obs_env(["L_hip_joint", "L_knee_joint", "R_hip_joint", "R_knee_joint"])
  actor = torch.arange(22.0).reshape(2, 11)
  critic = torch.arange(22.0).reshape(2, 11)
  critic[:, -1] = torch.tensor([0.0, 1.0])  # sample 1 is in a jump
  obs = TensorDict({"actor": actor, "critic": critic}, batch_size=[2])
  out, _ = symmetry.mirror(env, obs=obs)
  m = out[2:]
  # Sample 0: base terms unchanged, joints L<->R, foot force blocks swapped.
  assert m["actor"][0, :3].tolist() == actor[0, :3].tolist()
  assert m["actor"][0, 3:7].tolist() == [5.0, 6.0, 3.0, 4.0]
  assert m["critic"][0, 4:10].tolist() == [7.0, 8.0, 9.0, 4.0, 5.0, 6.0]
  # Sample 1 (jumping) mirrors to itself; mirroring twice is the identity.
  assert torch.equal(m["actor"][1], actor[1])
  twice, _ = symmetry.mirror(env, obs=m)
  assert torch.equal(twice[2:]["actor"][0], actor[0])
  symmetry.mirror(env, obs=obs)  # sets the mask for the actions call
  _, a = symmetry.mirror(env, actions=torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 2))
  assert a is not None
  assert a[2].tolist() == [3.0, 4.0, 1.0, 2.0] and a[3].tolist() == [1.0, 2.0, 3.0, 4.0]
  symmetry._cache.clear()


def test_jump_new_constraints_and_symmetry():
  from mjlab.tasks.velocity.config.c1 import (
    C1_JUMP_LAND_CONSTRAINTS,
    C1_JUMP_NEW_CONSTRAINTS,
    C1_SYMMETRY_CFG,
  )

  assert set(C1_JUMP_NEW_CONSTRAINTS) == set(C1_SOFT_CONSTRAINTS) | {"landing_force"}
  assert (
    C1_JUMP_NEW_CONSTRAINTS["landing_force"]
    is C1_JUMP_LAND_CONSTRAINTS["landing_force"]
  )
  for k in JUMP_GATED:
    assert C1_JUMP_NEW_CONSTRAINTS[k].gate is jump.not_airborne_jump
  assert (
    C1_SYMMETRY_CFG["use_mirror_loss"] and not C1_SYMMETRY_CFG["use_data_augmentation"]
  )
  cfg = load_env_cfg("Mjlab-Velocity-Flat-C1-JumpNew")
  heat = cfg.rewards["knee_heat"]
  assert heat.func is jump.knee_heat and heat.weight == -0.15
  train = cfg.commands["jump"]
  play = load_env_cfg("Mjlab-Velocity-Flat-C1-JumpNew", play=True).commands["jump"]
  assert isinstance(train, jump.JumpCommandCfg) and isinstance(
    play, jump.JumpCommandCfg
  )
  assert [s[2] for s in train.height_stages] == [0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05]
  assert (
    train.height_stages[0][0] == 1000 * 24 and train.height_stages[-1][0] == 4000 * 24
  )
  assert play.height_range == (0.70, 1.05) and play.height_stages == ()


def test_knee_heat_scales_down_with_speed_and_skips_jumps():
  env, _, _ = _fake_env(n=3)
  term = jump.JumpCommand(
    jump.JumpCommandCfg(resampling_time_range=(100.0, 100.0)), env
  )
  robot = env.scene["robot"]
  robot.actuator_names = ("L_hip_joint", "R_hip_joint", "L_knee_joint", "R_knee_joint")
  robot.data.actuator_force = torch.tensor([[99.0, 99.0, 43.0, 43.0]] * 3)
  cmd = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0]])
  env.command_manager = SimpleNamespace(
    get_term=lambda name: term, get_command=lambda name: cmd
  )
  term._trigger(torch.tensor([2]), torch.tensor([0.8]))  # robot 2 is jumping
  r = jump.knee_heat(env, rated_torque=43.0, fast_speed=2.0)
  # Two knees at rating: 2.0 standing, half at 1 m/s, 0 while jumping; hips ignored.
  assert r.tolist() == [2.0, 1.0, 0.0]


def test_viser_jump_button_triggers_a_manual_jump():
  import contextlib

  handles: dict = {}

  class Handle:
    def __init__(self, label, value=None):
      self.value, self._cbs = value, []
      handles[label] = self

    def on_update(self, f):
      self._cbs.append(f)
      return f

    on_click = on_update

    def fire(self):
      for f in self._cbs:
        f(None)

  gui = SimpleNamespace(
    add_folder=lambda name: contextlib.nullcontext(),
    add_checkbox=lambda label, initial_value: Handle(label, initial_value),
    add_slider=lambda label, min, max, step, initial_value: Handle(
      label, initial_value
    ),
    add_button=lambda label: Handle(label),
  )
  env, _, _ = _fake_env()
  cfg = jump.JumpCommandCfg(
    resampling_time_range=(100.0, 100.0),
    height_range=(0.70, 0.75),
    height_stages=((0, 0.70, 0.75), (100, 0.70, 1.05)),
  )
  term = jump.JumpCommand(cfg, env)
  term.create_gui("jump", SimpleNamespace(gui=gui), lambda: 0)  # type: ignore[arg-type]
  assert term.height_limits() == (0.70, 1.05)
  handles["Height (m)"].value = 0.95
  handles["Jump"].fire()
  assert term.manual_only and term.manual_trigger == 0.95
  term._update_command(None)
  assert term.phase[0] == jump.ARMED and term.height[0] == 0.95


def test_swing_symmetry_flags_a_limp_only_while_walking():
  from mjlab.tasks.velocity.mdp import constraints as cstr

  t = torch.tensor([[0.30, 0.20], [0.30, 0.28], [0.30, 0.20], [0.0, 0.25]])
  feet = SimpleNamespace(data=SimpleNamespace(last_air_time=t))
  cmd = torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
  env = SimpleNamespace(
    scene={"feet": feet}, command_manager=SimpleNamespace(get_command=lambda n: cmd)
  )
  c = cstr.swing_symmetry(env, "feet", "twist", limit=0.04)
  # limp (0.10 s) violates; 0.02 s is fine; standing and no swing yet are off
  assert c[0] > 0 and c[1] < 0 and c[2] < 0 and c[3] < 0


def test_symft_task_fixes_curricula_at_their_final_values():
  cfg = load_env_cfg("Mjlab-Velocity-Flat-C1-JumpNew-SymFT")
  j = cfg.commands["jump"]
  assert isinstance(j, jump.JumpCommandCfg)
  assert j.start_step == 0 and j.height_stages == () and j.height_range == (0.70, 1.05)
  stages = cfg.curriculum["command_vel"].params["velocity_stages"]
  assert stages == [{"step": 0, "lin_vel_x": (-2.0, 5.0)}]
  runner = load_runner_cls("Mjlab-Velocity-Flat-C1-JumpNew-SymFT")
  cells = {
    n: c.cell_contents
    for n, c in zip(
      runner.__init__.__code__.co_freevars,
      runner.__init__.__closure__,  # type: ignore[union-attr]
      strict=True,
    )
  }
  assert cells["cat_kwargs"] == {"ramp_steps": 1}
  assert "swing_symmetry" in cells["constraints"]
  assert "knee_heat" not in cfg.rewards
  assert cfg.rewards["motor_heat"].func is jump.motor_heat
  assert cfg.rewards["motor_heat"].weight == -0.1

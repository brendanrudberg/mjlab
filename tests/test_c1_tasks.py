"""The C1 methods compared in the paper must differ only where intended."""

from types import SimpleNamespace

import pytest
import torch
import yaml

import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.asset_zoo.robots.caltech_c1.c1_constants import NO_LOAD_SPEED
from mjlab.envs.mdp.actions.actions import BaseAction
from mjlab.tasks.registry import load_env_cfg, load_runner_cls
from mjlab.tasks.velocity.config.c1 import (
  C1_SOFT_CONSTRAINTS,
  PENALTY_WEIGHT,
  C1PenaltyRunner,
  c1_constraints_with_max_p,
)
from mjlab.tasks.velocity.config.c1.constraints_cfg import c1_constraints
from mjlab.tasks.velocity.config.c1.env_cfgs import (
  SELF_COLLISION_SENSOR,
  caltech_c1_flat_env_cfg,
  caltech_c1_flat_vanilla_env_cfg,
)
from mjlab.tasks.velocity.mdp import constraints as cstr
from mjlab.tasks.velocity.mdp.motor_overload import MotorOverload, motor_load


@pytest.mark.parametrize("play", [False, True])
def test_vanilla_matches_cat_except_rewards(play):
  cat = caltech_c1_flat_env_cfg(play=play)
  vanilla = caltech_c1_flat_vanilla_env_cfg(play=play)

  # No method has an action-rate term.
  assert "action_rate_l2" not in vanilla.rewards
  # The intended differences: the reward set and the sensor one reward reads.
  assert vanilla.rewards != cat.rewards
  assert vanilla.scene.sensors[-1] == SELF_COLLISION_SENSOR
  vanilla.scene.sensors = vanilla.scene.sensors[:-1]
  vanilla.rewards = cat.rewards

  # Compare as train.py records the config in params/env.yaml. Dataclass ==
  # would compare the per-call lambdas in the robot cfg by identity.
  assert yaml.dump(vanilla) == yaml.dump(cat)


@pytest.mark.parametrize("play", [False, True])
def test_penalized_env_is_cat_env(play):
  # Penalized differs from CaT only in its runner, which subtracts CaT's soft
  # constraint violations from the reward instead of terminating on them.
  cat = load_env_cfg("Mjlab-Velocity-Flat-C1", play=play)
  penalized = load_env_cfg("Mjlab-Velocity-Flat-C1-Penalized", play=play)
  assert yaml.dump(penalized) == yaml.dump(cat)
  assert load_runner_cls("Mjlab-Velocity-Flat-C1-Penalized") is C1PenaltyRunner
  soft = {k for k, c in c1_constraints().items() if c.max_p < 1.0}
  assert set(C1_SOFT_CONSTRAINTS) == soft and PENALTY_WEIGHT == 1.0


def test_joint_target_rate_is_action_rate_in_rad_per_s():
  scale, dt = 0.157, 0.02
  term = BaseAction.__new__(BaseAction)
  term._scale = scale
  env = SimpleNamespace(
    step_dt=dt,
    action_manager=SimpleNamespace(
      action=torch.tensor([[1.0, -0.5]]),
      prev_action=torch.tensor([[0.0, 0.5]]),
      get_term=lambda name: term,
    ),
  )
  limit = NO_LOAD_SPEED
  rate = cstr.joint_target_rate(env, limit=limit) + limit
  expected = (cstr.action_rate(env, limit=0.0) * scale).float()
  torch.testing.assert_close(rate, expected)


def test_motor_limits_live_only_in_the_hardware_model():
  cfg = caltech_c1_flat_env_cfg()
  assert cfg.events["motor_overload"].func is MotorOverload
  for group in ("actor", "critic"):
    assert cfg.observations[group].terms["motor_load"].func is motor_load
  # Joint speed and torque limits are hardware only. The action-rate
  # constraint is a smoothness limit from CaT's own set (2026-12-06), not a
  # motor limit.
  speed_or_torque = {cstr.joint_velocity, cstr.joint_torque}
  assert not speed_or_torque & {c.func for c in c1_constraints().values()}


@pytest.mark.parametrize("w", [0.3, 3.0])
def test_penalty_weight_tasks_differ_only_in_weight(w):
  task = f"Mjlab-Velocity-Flat-C1-Penalized-W{w:g}"
  assert yaml.dump(load_env_cfg(task)) == yaml.dump(
    load_env_cfg("Mjlab-Velocity-Flat-C1")
  )
  runner = load_runner_cls(task)
  assert runner is not None and runner.PENALTY_WEIGHT == w  # type: ignore[attr-defined]
  assert C1PenaltyRunner.PENALTY_WEIGHT == 1.0


@pytest.mark.parametrize("p", [0.1, 0.5])
def test_max_p_dial_tasks_differ_only_in_soft_max_p(p):
  task = f"Mjlab-Velocity-Flat-C1-Pmax{p:g}"
  assert yaml.dump(load_env_cfg(task)) == yaml.dump(
    load_env_cfg("Mjlab-Velocity-Flat-C1")
  )
  dial, base = c1_constraints_with_max_p(p), c1_constraints()
  assert dial.keys() == base.keys()
  for k in base:
    want = base[k].max_p if base[k].max_p >= 1.0 else p
    assert dial[k].max_p == want and dial[k].func is base[k].func


@pytest.mark.parametrize("a", [0.01, 0.1, 1.0])
def test_hinge_tasks_differ_only_in_runner(a):
  task = f"Mjlab-Velocity-Flat-C1-Hinge-A{a:g}"
  assert yaml.dump(load_env_cfg(task)) == yaml.dump(
    load_env_cfg("Mjlab-Velocity-Flat-C1")
  )
  runner = load_runner_cls(task)
  assert runner is not None and runner.PENALTY_WEIGHT == a  # type: ignore[attr-defined]


def test_hinge_is_the_raw_violation_sum():
  from mjlab.rl.cat import CaT, ConstraintCfg

  values = {
    "a": torch.tensor([[0.5, -1.0], [3.0, 2.0]]),
    "b": torch.tensor([0.2, -0.1]),
  }
  cat = CaT(
    {k: ConstraintCfg(lambda env, k=k: values[k]) for k in values}, device="cpu"
  )
  cat.compute(SimpleNamespace(common_step_counter=0, num_envs=2))
  torch.testing.assert_close(cat.last_hinge, torch.tensor([0.7, 5.0]))


@pytest.mark.parametrize(
  "task,base,donor",
  [
    (
      "Mjlab-Velocity-Flat-C1-Penalized-Gauss",
      "Mjlab-Velocity-Flat-C1-Penalized",
      "Mjlab-Velocity-Flat-C1-Vanilla",
    ),
    (
      "Mjlab-Velocity-Flat-C1-Vanilla-Prog",
      "Mjlab-Velocity-Flat-C1-Vanilla",
      "Mjlab-Velocity-Flat-C1",
    ),
  ],
)
def test_tracking_swaps_change_only_the_tracking_term(task, base, donor):
  t, b, d = load_env_cfg(task), load_env_cfg(base), load_env_cfg(donor)
  track = "track_smoothed_linear_velocity"
  assert yaml.dump(t.rewards[track]) == yaml.dump(d.rewards[track])
  assert yaml.dump(t.rewards[track]) != yaml.dump(b.rewards[track])
  t.rewards[track] = b.rewards[track]
  assert yaml.dump(t) == yaml.dump(b)
  assert load_runner_cls(task) is load_runner_cls(base)

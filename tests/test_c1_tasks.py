"""The C1 methods compared in the paper must differ only where intended."""

from types import SimpleNamespace

import pytest
import torch
import yaml

from mjlab.asset_zoo.robots.caltech_c1.c1_constants import NO_LOAD_SPEED
from mjlab.envs.mdp.actions.actions import BaseAction
from mjlab.rl.cat import cat_penalty
from mjlab.tasks.velocity.config.c1.constraints_cfg import HARDWARE, c1_constraints
from mjlab.tasks.velocity.config.c1.env_cfgs import (
  SELF_COLLISION_SENSOR,
  caltech_c1_flat_env_cfg,
  caltech_c1_flat_penalized_env_cfg,
  caltech_c1_flat_vanilla_env_cfg,
)
from mjlab.tasks.velocity.mdp import constraints as cstr


@pytest.mark.parametrize("play", [False, True])
def test_vanilla_matches_cat_except_rewards(play):
  cat = caltech_c1_flat_env_cfg(play=play)
  vanilla = caltech_c1_flat_vanilla_env_cfg(play=play)

  # The intended differences: the reward set and the sensor one reward reads.
  # The motor's continuous rating is in it, as a penalty.
  term = vanilla.rewards["hardware_penalty"]
  assert term.func is cat_penalty and term.weight < 0
  assert set(term.params["constraints"]) == set(HARDWARE)
  assert set(HARDWARE) <= set(c1_constraints())
  assert vanilla.rewards != cat.rewards
  assert vanilla.scene.sensors[-1] == SELF_COLLISION_SENSOR
  vanilla.scene.sensors = vanilla.scene.sensors[:-1]
  vanilla.rewards = cat.rewards

  # Compare as train.py records the config in params/env.yaml. Dataclass ==
  # would compare the per-call lambdas in the robot cfg by identity.
  assert yaml.dump(vanilla) == yaml.dump(cat)


@pytest.mark.parametrize("play", [False, True])
def test_penalized_is_cat_plus_soft_constraint_penalty(play):
  cat = caltech_c1_flat_env_cfg(play=play)
  penalized = caltech_c1_flat_penalized_env_cfg(play=play)

  term = penalized.rewards.pop("constraint_penalty")
  assert term.func is cat_penalty and term.weight < 0
  soft = {k for k, c in c1_constraints().items() if c.max_p < 1.0}
  assert set(term.params["constraints"]) == soft
  assert yaml.dump(penalized) == yaml.dump(cat)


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


def test_running_rms_converges_and_resets_each_episode():
  dt, window = 0.02, 2.0
  rms = cstr.RunningRms()
  robot = SimpleNamespace(data=SimpleNamespace(actuator_force=torch.full((1, 2), 50.0)))
  env = SimpleNamespace(
    step_dt=dt, scene={"robot": robot}, episode_length_buf=torch.tensor([1])
  )

  out = None
  for step in range(1, 1001):  # 20 s at a constant 50 N*m
    env.episode_length_buf = torch.tensor([step])
    out = rms(env, quantity="torque", limit=43.0, window=window)
  assert out is not None
  torch.testing.assert_close(out, torch.full((1, 2), 7.0), atol=1e-2, rtol=0)

  env.episode_length_buf = torch.tensor([0])  # new episode: back to a cool start
  out = rms(env, quantity="torque", limit=43.0, window=window)
  expected = 50.0 * (dt / window) ** 0.5 - 43.0
  torch.testing.assert_close(out, torch.full((1, 2), expected))

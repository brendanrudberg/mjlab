"""The C1 methods compared in the paper must differ only where intended."""

import pytest
import yaml

from mjlab.tasks.velocity.config.c1.env_cfgs import (
  SELF_COLLISION_SENSOR,
  caltech_c1_flat_env_cfg,
  caltech_c1_flat_vanilla_env_cfg,
)


@pytest.mark.parametrize("play", [False, True])
def test_vanilla_matches_cat_except_rewards(play):
  cat = caltech_c1_flat_env_cfg(play=play)
  vanilla = caltech_c1_flat_vanilla_env_cfg(play=play)

  # The intended differences: the reward set and the sensor one reward reads.
  assert vanilla.rewards != cat.rewards
  assert vanilla.scene.sensors[-1] == SELF_COLLISION_SENSOR
  vanilla.scene.sensors = vanilla.scene.sensors[:-1]
  vanilla.rewards = cat.rewards

  # Compare as train.py records the config in params/env.yaml. Dataclass ==
  # would compare the per-call lambdas in the robot cfg by identity.
  assert yaml.dump(vanilla) == yaml.dump(cat)

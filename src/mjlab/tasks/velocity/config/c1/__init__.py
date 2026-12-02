from mjlab.rl.cat import make_cat_runner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .constraints_cfg import C1_CONSTRAINTS as C1_CONSTRAINTS
from .constraints_cfg import FEET as FEET
from .env_cfgs import (
  MOTOR_HEAT_WEIGHT,
  caltech_c1_flat_env_cfg,
  caltech_c1_flat_hw_penalty_env_cfg,
  caltech_c1_flat_penalized_env_cfg,
  caltech_c1_flat_vanilla_env_cfg,
  caltech_c1_rough_env_cfg,
)
from .rl_cfg import caltech_c1_ppo_runner_cfg

C1CaTRunner = make_cat_runner(VelocityOnPolicyRunner, C1_CONSTRAINTS)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-C1",
  env_cfg=caltech_c1_rough_env_cfg(),
  play_env_cfg=caltech_c1_rough_env_cfg(play=True),
  rl_cfg=caltech_c1_ppo_runner_cfg(),
  runner_cls=C1CaTRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1",
  env_cfg=caltech_c1_flat_env_cfg(),
  play_env_cfg=caltech_c1_flat_env_cfg(play=True),
  rl_cfg=caltech_c1_ppo_runner_cfg(),
  runner_cls=C1CaTRunner,
)


def _hw_penalty_rl_cfg():
  cfg = caltech_c1_ppo_runner_cfg()
  # Log folder <timestamp>_hw_penalty_<weight>, e.g. ..._hw_penalty_0.3.
  cfg.run_name = f"hw_penalty_{abs(MOTOR_HEAT_WEIGHT):g}"
  return cfg


# Same as Flat-C1 plus rewards penalizing motor heat and near-rated joint speed.
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1-HwPenalty",
  env_cfg=caltech_c1_flat_hw_penalty_env_cfg(),
  play_env_cfg=caltech_c1_flat_hw_penalty_env_cfg(play=True),
  rl_cfg=_hw_penalty_rl_cfg(),
  runner_cls=C1CaTRunner,
)


# Vanilla baseline for the CaT comparison: the same task trained with reward
# shaping and plain PPO (no constraints). Entropy 0.01 as in planar-base 128a851;
# at CaT's 0.05 it collapsed once commands reached 5 m/s.
def _vanilla_rl_cfg():
  cfg = caltech_c1_ppo_runner_cfg(entropy_coef=0.01)
  cfg.run_name = "vanilla"  # log folder <timestamp>_vanilla
  return cfg


register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1-Vanilla",
  env_cfg=caltech_c1_flat_vanilla_env_cfg(),
  play_env_cfg=caltech_c1_flat_vanilla_env_cfg(play=True),
  rl_cfg=_vanilla_rl_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


# Penalized vanilla: CaT's soft constraints as reward penalties, plain PPO. Only
# how the constraints are enforced differs from Mjlab-Velocity-Flat-C1.
def _penalized_rl_cfg():
  cfg = caltech_c1_ppo_runner_cfg()
  cfg.run_name = "penalized"  # log folder <timestamp>_penalized
  return cfg


register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1-Penalized",
  env_cfg=caltech_c1_flat_penalized_env_cfg(),
  play_env_cfg=caltech_c1_flat_penalized_env_cfg(play=True),
  rl_cfg=_penalized_rl_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

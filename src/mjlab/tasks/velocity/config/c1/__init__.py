from copy import deepcopy
from dataclasses import replace

from mjlab.rl.cat import make_cat_runner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .constraints_cfg import C1_CONSTRAINTS as C1_CONSTRAINTS
from .constraints_cfg import FEET as FEET
from .constraints_cfg import c1_constraints
from .env_cfgs import (
  MOTOR_HEAT_WEIGHT,
  caltech_c1_flat_env_cfg,
  caltech_c1_flat_hw_penalty_env_cfg,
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


# Penalized vanilla: CaT's task and soft constraints, computed at the same point
# in the step with the same normalization and ramp, but subtracted from the
# reward (w * delta) instead of used as terminations. Only the runner differs
# from Mjlab-Velocity-Flat-C1. delta peaks at max_p = 0.25, so at w = 1 the
# largest per-step penalty equals the largest share of the tracking reward CaT
# can take away.
PENALTY_WEIGHT = 1.0
C1_SOFT_CONSTRAINTS = {k: c for k, c in c1_constraints().items() if c.max_p < 1.0}
C1PenaltyRunner = make_cat_runner(
  VelocityOnPolicyRunner, C1_SOFT_CONSTRAINTS, penalty_weight=PENALTY_WEIGHT
)


def _penalized_rl_cfg():
  cfg = caltech_c1_ppo_runner_cfg()
  cfg.run_name = "penalized"  # log folder <timestamp>_penalized
  return cfg


register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1-Penalized",
  env_cfg=caltech_c1_flat_env_cfg(),
  play_env_cfg=caltech_c1_flat_env_cfg(play=True),
  rl_cfg=_penalized_rl_cfg(),
  runner_cls=C1PenaltyRunner,
)


# Penalty-weight sweep (2026-12-06): w = 0.3 and 3 around the default 1, run at
# penalized's winning entropy, so the baseline isn't judged at one untuned
# weight. Task ids Mjlab-Velocity-Flat-C1-Penalized-W0.3 and -W3.
PENALTY_WEIGHT_SWEEP = (0.3, 3.0, 10.0)  # 10 added 2026-12-08 for the dial runs
for _w in PENALTY_WEIGHT_SWEEP:
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-C1-Penalized-W{_w:g}",
    env_cfg=caltech_c1_flat_env_cfg(),
    play_env_cfg=caltech_c1_flat_env_cfg(play=True),
    rl_cfg=_penalized_rl_cfg(),
    runner_cls=make_cat_runner(
      VelocityOnPolicyRunner, C1_SOFT_CONSTRAINTS, penalty_weight=_w
    ),
  )


# CaT's dial (2026-12-08): the soft constraints' max_p at 0.1 and 0.5 around the
# default 0.25, so CaT gets a trade-off curve like penalized's weight. Task ids
# Mjlab-Velocity-Flat-C1-Pmax0.1 and -Pmax0.5; only the runner differs.
CAT_MAX_P_DIAL = (0.1, 0.5)


def c1_constraints_with_max_p(max_p: float):
  out = {}
  for k, c in c1_constraints().items():
    out[k] = c if c.max_p >= 1.0 else replace(c, max_p=max_p)
  return out


for _p in CAT_MAX_P_DIAL:
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-C1-Pmax{_p:g}",
    env_cfg=caltech_c1_flat_env_cfg(),
    play_env_cfg=caltech_c1_flat_env_cfg(play=True),
    rl_cfg=caltech_c1_ppo_runner_cfg(),
    runner_cls=make_cat_runner(VelocityOnPolicyRunner, c1_constraints_with_max_p(_p)),
  )


# Hinge baseline (2026-12-08): penalized with the raw, unnormalized penalty
# alpha * sum_i max(0, c_i) instead of w * delta, as in LoComposition (arXiv
# 2606.15896). Tests whether penalized's result depends on CaT's normalization.
# Task ids Mjlab-Velocity-Flat-C1-Hinge-A<alpha>; only the runner differs.
HINGE_ALPHAS = (0.01, 0.1, 1.0)
for _a in HINGE_ALPHAS:
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-C1-Hinge-A{_a:g}",
    env_cfg=caltech_c1_flat_env_cfg(),
    play_env_cfg=caltech_c1_flat_env_cfg(play=True),
    rl_cfg=_penalized_rl_cfg(),
    runner_cls=make_cat_runner(
      VelocityOnPolicyRunner, C1_SOFT_CONSTRAINTS, penalty_weight=_a, hinge=True
    ),
  )


# Tracking-reward swaps (2026-12-08), one change each: penalized with shaped
# vanilla's Gaussian tracking term, and shaped vanilla with CaT's progress-ratio
# tracking term. Separates the tracking reward from the behaviour terms in the
# penalized-vs-vanilla gap.
TRACK = "track_smoothed_linear_velocity"


def _with_tracking_from(cfg, donor):
  cfg.rewards[TRACK] = deepcopy(donor.rewards[TRACK])
  return cfg


register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1-Penalized-Gauss",
  env_cfg=_with_tracking_from(
    caltech_c1_flat_env_cfg(), caltech_c1_flat_vanilla_env_cfg()
  ),
  play_env_cfg=_with_tracking_from(
    caltech_c1_flat_env_cfg(play=True), caltech_c1_flat_vanilla_env_cfg(play=True)
  ),
  rl_cfg=_penalized_rl_cfg(),
  runner_cls=C1PenaltyRunner,
)
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1-Vanilla-Prog",
  env_cfg=_with_tracking_from(
    caltech_c1_flat_vanilla_env_cfg(), caltech_c1_flat_env_cfg()
  ),
  play_env_cfg=_with_tracking_from(
    caltech_c1_flat_vanilla_env_cfg(play=True), caltech_c1_flat_env_cfg(play=True)
  ),
  rl_cfg=_vanilla_rl_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

from copy import deepcopy
from dataclasses import replace

from mjlab.rl.cat import ConstraintCfg, make_cat_runner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.mdp import constraints as cstr
from mjlab.tasks.velocity.mdp.jump import (
  jumping,
  not_airborne_jump,
  not_jumping,
  walking_only,
)
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .constraints_cfg import C1_CONSTRAINTS as C1_CONSTRAINTS
from .constraints_cfg import FEET as FEET
from .constraints_cfg import c1_constraints
from .env_cfgs import (
  MOTOR_HEAT_WEIGHT,
  caltech_c1_flat_env_cfg,
  caltech_c1_flat_hw_penalty_env_cfg,
  caltech_c1_flat_jump_env_cfg,
  caltech_c1_flat_jump_minrise_env_cfg,
  caltech_c1_flat_jump_new_env_cfg,
  caltech_c1_flat_jump_noshape_env_cfg,
  caltech_c1_flat_jump_parabola_env_cfg,
  caltech_c1_flat_jump_symft_env_cfg,
  caltech_c1_flat_vanilla_env_cfg,
  caltech_c1_rough_env_cfg,
  with_com_height,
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


# CaP with control barrier function constraints (2026-12-09): penalized (w = 1)
# with base_pitch and hip_bounds in CBF form, -(dh/dt + alpha * h), so the
# policy is charged for approaching those limits too fast, not only for
# crossing them. Only these two are converted: they are smooth functions of the
# state with analytic dh/dt. The others are timing (air time), contact-gated
# (swing clearance), velocity-level (foot slip) or action-level (action rate)
# limits and stay as crossing constraints. alpha from logs/cbf/alpha_probe.py on
# final1 CaT s6 / penalized s7: alpha <= 2 flags 30-99% of a compliant policy's
# steps (penalises normal hip swing); alpha = 50 is close to crossing; 10 and
# 20 lie between. Task ids Mjlab-Velocity-Flat-C1-Penalized-Cbf<alpha>; only
# the runner differs from Mjlab-Velocity-Flat-C1-Penalized.
CBF_ALPHAS = (10.0, 20.0)


def c1_soft_constraints_cbf(alpha: float):
  out = {}
  for k, c in C1_SOFT_CONSTRAINTS.items():
    if k == "base_pitch":
      out["base_pitch_cbf"] = replace(
        c, func=cstr.base_pitch_cbf, params={**c.params, "alpha": alpha}
      )
    elif k == "hip_bounds":
      out["hip_bounds_cbf"] = replace(
        c, func=cstr.joint_bounds_cbf, params={**c.params, "alpha": alpha}
      )
    else:
      out[k] = c
  return out


for _a in CBF_ALPHAS:
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-C1-Penalized-Cbf{_a:g}",
    env_cfg=caltech_c1_flat_env_cfg(),
    play_env_cfg=caltech_c1_flat_env_cfg(play=True),
    rl_cfg=_penalized_rl_cfg(),
    runner_cls=make_cat_runner(
      VelocityOnPolicyRunner,
      c1_soft_constraints_cbf(_a),
      penalty_weight=PENALTY_WEIGHT,
    ),
  )


# Lenient CaT, strength-matched to CaP (2026-12-09). A violation costs CaT about
# max_p / (1 - gamma) = 250 * max_p steps of reward (gamma 0.996) and CaP
# w * max_p(0.25) = 0.25 * w steps, so max_p ~ w / 1000 matches CaP's weight.
# The ramp starts at max_p / 5 (start_horizon = 5 / max_p), the same 5x span as
# CaP's ramp; CaT's default start of p = 1/20 would sit above these max_p and
# ramp down. Task ids Mjlab-Velocity-Flat-C1-CatMatched<max_p>.
CAT_MATCHED_MAX_P = (0.001, 0.003, 0.01)
for _p in CAT_MATCHED_MAX_P:
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-C1-CatMatched{_p:g}",
    env_cfg=caltech_c1_flat_env_cfg(),
    play_env_cfg=caltech_c1_flat_env_cfg(play=True),
    rl_cfg=caltech_c1_ppo_runner_cfg(),
    runner_cls=make_cat_runner(
      VelocityOnPolicyRunner, c1_constraints_with_max_p(_p), start_horizon=5.0 / _p
    ),
  )


# Commanded jumps with CaP (2026-12-09): penalized (w = 1) on the jump env.
# The walking-gait limits (air_time_min, air_time_max, swing_clearance) are
# gated off during the jump window (trigger to landing + 0.3 s); flight breaks
# them by design. Pitch, hip bounds, foot slip and action rate stay on.
JUMP_GATED = ("air_time_min", "air_time_max", "swing_clearance")
C1_JUMP_CONSTRAINTS = {
  k: replace(c, gate=not_jumping) if k in JUMP_GATED else c
  for k, c in C1_SOFT_CONSTRAINTS.items()
}


def _jump_rl_cfg():
  cfg = caltech_c1_ppo_runner_cfg()
  cfg.run_name = "jump"
  return cfg


register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1-Jump",
  env_cfg=caltech_c1_flat_jump_env_cfg(),
  play_env_cfg=caltech_c1_flat_jump_env_cfg(play=True),
  rl_cfg=_jump_rl_cfg(),
  runner_cls=make_cat_runner(
    VelocityOnPolicyRunner, C1_JUMP_CONSTRAINTS, penalty_weight=PENALTY_WEIGHT
  ),
)


# Jump variants (2026-12-09), one change each from Mjlab-Velocity-Flat-C1-Jump:
# -NoShape (landing reward only), -Parabola (flight path tracking instead of
# shaping), -Land (plus a landing-force constraint). The force limit, 3 body
# weights per foot (18.6 kg), is a placeholder until the hardware's tolerance is
# known; it applies only inside the jump window.
C1_MASS_KG = 18.6
LANDING_FORCE_LIMIT = 3.0 * C1_MASS_KG * 9.81
C1_JUMP_LAND_CONSTRAINTS = {
  **C1_JUMP_CONSTRAINTS,
  "landing_force": ConstraintCfg(
    cstr.foot_force,
    {"sensor_name": FEET, "limit": LANDING_FORCE_LIMIT},
    gate=jumping,
  ),
}
_JUMP_RUNNER = make_cat_runner(
  VelocityOnPolicyRunner, C1_JUMP_CONSTRAINTS, penalty_weight=PENALTY_WEIGHT
)
for _name, _env, _cons in (
  ("NoShape", caltech_c1_flat_jump_noshape_env_cfg, None),
  ("Parabola", caltech_c1_flat_jump_parabola_env_cfg, None),
  ("Land", caltech_c1_flat_jump_env_cfg, C1_JUMP_LAND_CONSTRAINTS),
  ("MinRise", caltech_c1_flat_jump_minrise_env_cfg, None),
):
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-C1-Jump-{_name}",
    env_cfg=_env(),
    play_env_cfg=_env(play=True),
    rl_cfg=_jump_rl_cfg(),
    runner_cls=_JUMP_RUNNER
    if _cons is None
    else make_cat_runner(VelocityOnPolicyRunner, _cons, penalty_weight=PENALTY_WEIGHT),
  )


# CoM-height versions of the jump tasks (2026-12-09): the same five, with the
# command as the centre-of-mass apex above the ground (with_com_height). Task
# ids Mjlab-Velocity-Flat-C1-JumpCom[-NoShape|-Parabola|-Land|-MinRise].
for _name, _env, _cons in (
  ("", caltech_c1_flat_jump_env_cfg, None),
  ("-NoShape", caltech_c1_flat_jump_noshape_env_cfg, None),
  ("-Parabola", caltech_c1_flat_jump_parabola_env_cfg, None),
  ("-Land", caltech_c1_flat_jump_env_cfg, C1_JUMP_LAND_CONSTRAINTS),
  ("-MinRise", caltech_c1_flat_jump_minrise_env_cfg, None),
):
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-C1-JumpCom{_name}",
    env_cfg=with_com_height(_env()),
    play_env_cfg=with_com_height(_env(play=True)),
    rl_cfg=_jump_rl_cfg(),
    runner_cls=_JUMP_RUNNER
    if _cons is None
    else make_cat_runner(VelocityOnPolicyRunner, _cons, penalty_weight=PENALTY_WEIGHT),
  )


# New jump controller (2026-12-09): walking constraints gated off only while
# airborne + landing, the landing-force constraint of -Jump-Land (best jump
# score in batch 1, one seed; added at the user's request ~20:45), mirror
# symmetry masked during jumps and recovery; the knee heat reward is in the env
# (caltech_c1_flat_jump_new_env_cfg). Task ids
# Mjlab-Velocity-Flat-C1-JumpNew[-NoShape|-Parabola] (the jump reward form).
C1_JUMP_NEW_CONSTRAINTS = {
  **{
    k: replace(c, gate=not_airborne_jump) if k in JUMP_GATED else c
    for k, c in C1_SOFT_CONSTRAINTS.items()
  },
  "landing_force": C1_JUMP_LAND_CONSTRAINTS["landing_force"],
}
C1_SYMMETRY_CFG = {
  "data_augmentation_func": "mjlab.tasks.velocity.config.c1.symmetry:mirror",
  "use_data_augmentation": False,
  "use_mirror_loss": True,
  "mirror_loss_coeff": 1.0,
}
_JUMP_NEW_RUNNER = make_cat_runner(
  VelocityOnPolicyRunner,
  C1_JUMP_NEW_CONSTRAINTS,
  penalty_weight=PENALTY_WEIGHT,
  symmetry_cfg=C1_SYMMETRY_CFG,
)
for _suffix, _reward in (
  ("", "shaping"),
  ("-NoShape", "noshape"),
  ("-Parabola", "parabola"),
):
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-C1-JumpNew{_suffix}",
    env_cfg=caltech_c1_flat_jump_new_env_cfg(reward=_reward),
    play_env_cfg=caltech_c1_flat_jump_new_env_cfg(play=True, reward=_reward),
    rl_cfg=_jump_rl_cfg(),
    runner_cls=_JUMP_NEW_RUNNER,
  )


# Symmetry fine-tune (2026-12-09 night, user): batch 2's controller with a
# swing-symmetry constraint (|left - right swing time| <= 0.04 s while walking),
# resumed from JumpNew-NoShape s2. The mirror loss made the policy equivariant
# (loss ~0.007) but the gait still limps at some speeds: an equivariant policy
# can settle into either of a mirrored pair of asymmetric gaits. ramp_steps = 1:
# constraints at full strength from the start (the resumed policy already
# walks; the step counter restarts at 0).
SWING_SYMMETRY_LIMIT = 0.04
C1_JUMP_SYMFT_CONSTRAINTS = {
  **C1_JUMP_NEW_CONSTRAINTS,
  "swing_symmetry": ConstraintCfg(
    cstr.swing_symmetry,
    {"sensor_name": FEET, "command_name": "twist", "limit": SWING_SYMMETRY_LIMIT},
    gate=walking_only,
  ),
}
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-C1-JumpNew-SymFT",
  env_cfg=caltech_c1_flat_jump_symft_env_cfg(),
  play_env_cfg=caltech_c1_flat_jump_symft_env_cfg(play=True),
  rl_cfg=_jump_rl_cfg(),
  runner_cls=make_cat_runner(
    VelocityOnPolicyRunner,
    C1_JUMP_SYMFT_CONSTRAINTS,
    penalty_weight=PENALTY_WEIGHT,
    symmetry_cfg=C1_SYMMETRY_CFG,
    ramp_steps=1,
  ),
)

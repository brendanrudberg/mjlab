"""The C1 constraint set, shared by the CaT task (as terminations), the
penalized vanilla task (as penalties), and the evaluation scripts (as limits)."""

from mjlab.asset_zoo.robots.caltech_c1.c1_constants import NO_LOAD_SPEED
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl.cat import ConstraintCfg
from mjlab.tasks.velocity.mdp import constraints as cstr

FEET = "feet_ground_contact"


def c1_constraints() -> dict[str, ConstraintCfg]:
  """Bolt / CaT constraint set, adapted to the planar C1. Built fresh per call
  because the SceneEntityCfgs inside are resolved in place.

  max_p 1.0 = hard; soft ones ramp from p = 0.05 up to max_p over ~1000
  iterations."""
  return {
    # Safety, soft. No torque constraint in phase 1 (load extraction): the
    # actuator effort limit is the only cap. Add cstr.joint_torque for phase 2.
    "joint_velocity": ConstraintCfg(cstr.joint_velocity, {"limit": 16}),
    # The position target may not move faster than the X8-120 can turn at no
    # load (16.5 rad/s); a faster target can't be followed. Replaces an
    # action-rate limit of 120 /s (18.8 rad/s of target) that had no hardware
    # basis.
    "joint_target_rate": ConstraintCfg(
      cstr.joint_target_rate, {"limit": NO_LOAD_SPEED}
    ),
    # Safety, hard.
    "upside_down": ConstraintCfg(cstr.upside_down, max_p=1.0),
    # Style, soft. 0.3 = |sin(pitch)| ~ 17.5 degrees.
    "base_pitch": ConstraintCfg(cstr.base_pitch, {"limit": 0.3}),
    # Gait, soft.
    # "one_foot_contact": ConstraintCfg(
    #  cstr.n_foot_contact, {"sensor_name": FEET, "number_of_desired_feet": 1},
    #  max_p=0.05,
    # ),
    "air_time_min": ConstraintCfg(
      cstr.air_time_min, {"sensor_name": FEET, "limit": 0.15}
    ),
    "air_time_max": ConstraintCfg(
      cstr.air_time_max, {"sensor_name": FEET, "limit": 0.5}
    ),
    "hip_bounds": ConstraintCfg(
      cstr.joint_bounds,
      {
        "lower": -1.15,
        "upper": 0.35,
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint",)),
      },
    ),
    # Capped so a skidding fall can't dilute every ordinary slip's penalty.
    "foot_slip": ConstraintCfg(
      cstr.foot_slip,
      {
        "sensor_name": FEET,
        "limit": 0.1,
        "max_slip": 0.5,
        "asset_cfg": SceneEntityCfg(
          "robot", site_names=("left_foot_contact", "right_foot_contact")
        ),
      },
    ),
    "swing_clearance": ConstraintCfg(
      cstr.swing_clearance,
      {
        "sensor_name": FEET,
        "min_height": 0.03,
        "asset_cfg": SceneEntityCfg(
          "robot", site_names=("left_foot_contact", "right_foot_contact")
        ),
      },
    ),
  }


C1_CONSTRAINTS = c1_constraints()

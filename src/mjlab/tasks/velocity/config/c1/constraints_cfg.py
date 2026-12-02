"""The C1 constraint set, shared by the CaT task (as terminations), the
penalized vanilla task (as penalties), and the evaluation scripts (as limits)."""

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
    # No joint speed or torque constraints: those limits live in the hardware
    # model, identical for every method. The X8-120 speed-torque curve caps
    # peak torque and driving speed, and the overload event (env_cfgs.py) cuts
    # torque back to the 43 N*m rating under sustained load.
    # No action-rate or target-rate constraint: with a PD actuator the target
    # offset is the torque command, and the X8-120 does not limit how fast
    # torque changes at the 50 Hz control rate. Smoothness is measured at
    # evaluation instead (record_video reports the joint target rate).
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

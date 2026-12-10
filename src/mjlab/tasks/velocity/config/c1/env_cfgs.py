"""Caltech C1 velocity environment configurations.

Starts from mjlab's shared velocity task and overrides C1-specific settings.
The main task trains with Constraints as Terminations (CaT): velocity tracking is
the only reward, and gait/safety behavior comes from the constraints registered in
c1/__init__.py. The vanilla baseline at the end of this file is the same task with
reward shaping instead. The penalized task uses CaT's env unchanged and only a
different runner (see c1/__init__.py); tests/test_c1_tasks.py checks that
rewards are all that differ.
"""

import math

from mjlab.asset_zoo.robots import C1_ACTION_SCALE, get_c1_robot_cfg
from mjlab.asset_zoo.robots.caltech_c1.c1_constants import RATED_SPEED, RATED_TORQUE
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg, jump
from mjlab.tasks.velocity.mdp.motor_overload import MotorOverload, motor_load
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

BASE_BODY = "base_link"
FOOT_SITES = ("left_foot_contact", "right_foot_contact")
FOOT_GEOMS = ("L_foot_geom", "R_foot_geom")


def caltech_c1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the C1 rough-terrain task with robot-specific overrides."""
  cfg = make_velocity_env_cfg()

  # ---------------------------------------------------------------------------
  # Scene and simulation.
  # ---------------------------------------------------------------------------
  cfg.scene.entities = {"robot": get_c1_robot_cfg()}
  cfg.viewer.body_name = BASE_BODY
  # PPO and CaT's batch-max normalization both need many parallel envs.
  # Play keeps the shared default of 1; override with --env.scene.num-envs.
  if not play:
    cfg.scene.num_envs = 4096

  cfg.sim.mujoco.iterations = 50
  cfg.sim.mujoco.ls_iterations = 50
  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  # ---------------------------------------------------------------------------
  # Sensors: bind inherited terrain sensors to C1 frames, add foot contact.
  # ---------------------------------------------------------------------------
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = BASE_BODY
    elif sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=site, entity="robot") for site in FOOT_SITES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

  # Read by the CaT gait constraints (contact count, air time).
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(L_foot_link|R_foot_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
    history_length=4,
  )

  body_ground_cfg = ContactSensorCfg(
    name="body_ground_contact",
    primary=ContactMatch(
      mode="body",
      pattern=r"^(base_link|L_thigh_link|R_thigh_link|L_shin_link|R_shin_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg, body_ground_cfg)

  # ---------------------------------------------------------------------------
  # Actions.
  # ---------------------------------------------------------------------------
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = C1_ACTION_SCALE

  # ---------------------------------------------------------------------------
  # Observations: the C1 XML has no IMU sensors yet, so use ground-truth base
  # velocities in their place.
  # ---------------------------------------------------------------------------
  imu_replacements = {
    "robot/imu_lin_vel": envs_mdp.base_lin_vel,
    "robot/imu_ang_vel": envs_mdp.base_ang_vel,
  }
  for group in ("actor", "critic"):
    for term in cfg.observations[group].terms.values():
      sensor_name = (term.params or {}).get("sensor_name")
      if sensor_name in imu_replacements:
        term.func = imu_replacements[sensor_name]
        term.params = {}
  # Each motor's running RMS torque over its rating (see Motor overload below).
  for group in ("actor", "critic"):
    cfg.observations[group].terms["motor_load"] = ObservationTermCfg(
      func=motor_load, params={"rated_torque": RATED_TORQUE}
    )

  # ---------------------------------------------------------------------------
  # Commands: planar forward motion only.
  # ---------------------------------------------------------------------------
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.9
  twist_cmd.ranges.lin_vel_x = (0.3, 1.0)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (0.0, 0.0)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.0
  # The shared config forces 20% of commands forward (|vx|); the curriculum
  # already sets the backward/forward mix.
  twist_cmd.rel_forward_envs = 0.0

  # ---------------------------------------------------------------------------
  # Events: bind inherited randomization to C1 geometry; spawn with small +-x speed.
  # ---------------------------------------------------------------------------
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (BASE_BODY,)
  cfg.events["reset_base"].params["velocity_range"]["x"] = (-0.3, 0.3)
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.25, 0.25)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.5, 0.5)
  # Motor overload: like the X8-120's driver, cut a motor's torque cap back to
  # its 43 N*m continuous rating while its running RMS torque (2 s window) is
  # above it. Part of the robot, so every method trains against the same limit.
  cfg.events["motor_overload"] = EventTermCfg(
    func=MotorOverload,
    mode="step",
    params={"rated_torque": RATED_TORQUE, "window": 2.0},
  )
  cfg.terminations["body_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": "body_ground_contact"},
  )
  cfg.terminations["nan"] = TerminationTermCfg(func=envs_mdp.nan_detection)

  # ---------------------------------------------------------------------------
  # Rewards: CaT uses velocity tracking only. The reward is progress toward the
  # command (vx / cmd, clipped to [0, 1]), so standing still earns nothing.
  # alpha=1.0 uses instantaneous vx; lower it to track a moving average.
  # ---------------------------------------------------------------------------
  cfg.rewards = {
    "track_smoothed_linear_velocity": RewardTermCfg(
      func=mdp.track_smoothed_linear_velocity,
      weight=1.0,
      params={"command_name": "twist", "std": 0.5, "alpha": 1.0},
    ),
  }

  # ---------------------------------------------------------------------------
  # Curriculum: alternately widen the backward and forward command range. Steps
  # count env steps, so N * 24 is PPO iteration N.
  # ---------------------------------------------------------------------------
  lin_vel_x_stages = [
    (0.3, 1.0),
    (0.0, 1.0),
    (-0.3, 1.0),
    (-0.3, 1.5),
    (-1.0, 1.5),
    (-1.0, 2.0),
    (-1.5, 2.0),
    (-1.5, 2.5),
    (-2.0, 2.5),
    (-2.0, 3.0),
    (-2.0, 3.5),
    (-2.0, 4.0),
    (-2.0, 4.5),
    (-2.0, 5.0),
  ]
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": i * 200 * 24, "lin_vel_x": lin_vel_x}
    for i, lin_vel_x in enumerate(lin_vel_x_stages)
  ]
  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  # ---------------------------------------------------------------------------
  # Play mode: long episodes, clean observations, randomized terrain resets.
  # ---------------------------------------------------------------------------
  if play:
    twist_cmd.ranges.lin_vel_x = (1.5, 1.5)
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    if (
      cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    ):
      terrain_gen = cfg.scene.terrain.terrain_generator
      terrain_gen.curriculum = False
      terrain_gen.num_cols = 5
      terrain_gen.num_rows = 5
      terrain_gen.border_width = 10.0

  return cfg


def caltech_c1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Derive the flat-terrain task from the C1 rough configuration."""
  cfg = caltech_c1_rough_env_cfg(play=play)

  # Simulation: a plane needs far fewer contacts.
  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Terrain: replace the generator with a plane and drop the terrain scan.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = tuple(
    sensor for sensor in (cfg.scene.sensors or ()) if sensor.name != "terrain_scan"
  )
  for group in ("actor", "critic"):
    del cfg.observations[group].terms["height_scan"]

  # Terminations and curriculum.
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(35.0)
  cfg.curriculum.pop("terrain_levels", None)

  return cfg


# Weights relative to the velocity-tracking reward (weight 1.0, value in [0, 1]).
# -0.1 (run 2026-11-20_14-22-40) cut hip RMS torque by only 2-4%. At iteration
# 3200 the heat term averaged ~1.55 at full speed, where tracking earned ~0.76,
# so -0.3 costs ~0.47 per step there and keeps the net reward positive (ending an
# episode early never pays); -0.5 would push it to zero or below.
MOTOR_HEAT_WEIGHT = -0.3
JOINT_SPEED_MARGIN_WEIGHT = -0.3


def caltech_c1_flat_hw_penalty_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat C1 task plus penalties for approaching the X8-120 ratings: motor heat
  ((torque / 43 N*m)^2, i.e. RMS torque against the continuous rating) and joint
  speed above 80% of the 13.3 rad/s rated speed."""
  cfg = caltech_c1_flat_env_cfg(play=play)
  cfg.rewards["motor_heat"] = RewardTermCfg(
    func=mdp.motor_heat,
    weight=MOTOR_HEAT_WEIGHT,
    params={"rated_torque": RATED_TORQUE},
  )
  cfg.rewards["joint_speed_margin"] = RewardTermCfg(
    func=mdp.joint_speed_margin,
    weight=JOINT_SPEED_MARGIN_WEIGHT,
    params={"rated_speed": RATED_SPEED, "start_fraction": 0.8},
  )
  return cfg


# ---------------------------------------------------------------------------
# Vanilla baseline: PPO with reward shaping and no constraints, for comparison
# against CaT. Built on the CaT task, so the robot, sim, observations, actions,
# commands, curriculum, events and terminations are shared by construction; only
# the rewards (and the self-contact sensor one of them reads) differ. Reproduces
# the planar-base setup of commit 128a851.
# ---------------------------------------------------------------------------
SELF_COLLISION_SENSOR = ContactSensorCfg(
  name="self_collision",
  primary=ContactMatch(mode="subtree", pattern=BASE_BODY, entity="robot"),
  secondary=ContactMatch(mode="subtree", pattern=BASE_BODY, entity="robot"),
  fields=("found", "force"),
  reduce="none",
  num_slots=1,
  history_length=4,
)


def vanilla_shaped_rewards() -> dict[str, RewardTermCfg]:
  """The shared velocity task's reward set with the C1 overrides."""
  rewards = make_velocity_env_cfg().rewards

  # Task: track forward speed (Gaussian kernel on a moving average); no yaw.
  rewards.pop("track_angular_velocity", None)
  weight = rewards.pop("track_linear_velocity").weight
  rewards["track_smoothed_linear_velocity"] = RewardTermCfg(
    func=mdp.track_smoothed_linear_velocity,
    weight=weight,
    params={"command_name": "twist", "std": 0.5, "alpha": 0.025, "kernel": "gaussian"},
  )

  # Posture and stability.
  rewards["upright"].weight = 0.3
  rewards["upright"].params["asset_cfg"].body_names = (BASE_BODY,)
  rewards["body_ang_vel"].weight = -0.05
  rewards["body_ang_vel"].params["asset_cfg"].body_names = (BASE_BODY,)
  rewards["pose"].weight = 0.2
  rewards["pose"].params["std_standing"] = {".*": 0.05}
  rewards["pose"].params["std_walking"] = {r".*hip.*": 0.3, r".*knee.*": 0.35}
  rewards["pose"].params["std_running"] = {r".*hip.*": 0.5, r".*knee.*": 0.6}
  rewards.pop("angular_momentum", None)

  # Gait and ground contact.
  rewards.pop("air_time", None)
  for name in ("foot_clearance", "foot_slip"):
    rewards[name].params["asset_cfg"].site_names = FOOT_SITES
  rewards["foot_slip"].weight = -1.0

  # Regularization. dof_pos_limits keeps the shared default. No action-rate
  # term: no method has a rate limit or penalty (CaT's was dropped for lack of a
  # hardware basis), so smoothness is measured at evaluation for all of them.
  rewards.pop("action_rate_l2")
  rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": SELF_COLLISION_SENSOR.name, "force_threshold": 10.0},
  )
  return rewards


def caltech_c1_flat_vanilla_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat C1 task with reward shaping in place of CaT's tracking-only reward."""
  cfg = caltech_c1_flat_env_cfg(play=play)
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (SELF_COLLISION_SENSOR,)
  cfg.rewards = vanilla_shaped_rewards()
  return cfg


# ---------------------------------------------------------------------------
# Commanded jumps (2026-12-09): the CaT/CaP task plus a jump command. The
# velocity command and tracking reward are unchanged, so the robot is asked to
# hold its forward speed through the jump.
# ---------------------------------------------------------------------------
# Jumps start after 1000 iterations (CaT's constraint ramp length), once the
# robot walks.
JUMP_START_STEP = 1000 * 24
# Reward scale: tracking pays <= 1 per step (x dt 0.02 -> 0.02). A perfect
# landing pays 100 x 0.02 = 2.0, two seconds of perfect tracking; jumps come
# every 2-4 s. Shaping telescopes to at most 50 x 0.02 = 1.0 per jump.
JUMP_LANDING_WEIGHT = 100.0
JUMP_SHAPING_WEIGHT = 50.0
JUMP_GAMMA = 0.996  # the agent's discount (rl_cfg); shaping must use the same


def caltech_c1_flat_jump_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = caltech_c1_flat_env_cfg(play=play)
  cfg.commands["jump"] = jump.JumpCommandCfg(
    resampling_time_range=(2.0, 4.0),
    start_step=0 if play else JUMP_START_STEP,
  )
  for group in ("actor", "critic"):
    cfg.observations[group].terms["jump_command"] = ObservationTermCfg(
      func=envs_mdp.generated_commands, params={"command_name": "jump"}
    )
  cfg.observations["critic"].terms["jump_phase"] = ObservationTermCfg(
    func=jump.jump_phase, params={"command_name": "jump"}
  )
  cfg.rewards["jump_landing"] = RewardTermCfg(
    func=jump.jump_landing,
    weight=JUMP_LANDING_WEIGHT,
    params={"command_name": "jump"},
  )
  cfg.rewards["jump_shaping"] = RewardTermCfg(
    func=jump.jump_shaping,
    weight=JUMP_SHAPING_WEIGHT,
    params={"command_name": "jump", "gamma": JUMP_GAMMA},
  )
  return cfg


# Jump variants (2026-12-09), one change each from caltech_c1_flat_jump_env_cfg.
# Parabola: the user's suggestion; per-step score in flight. A 0.15 m jump flies
# ~0.35 s (17 steps), so weight 6 pays ~6 x 0.02 x 17 = 2.0, the landing
# reward's scale.
JUMP_PARABOLA_WEIGHT = 6.0


def caltech_c1_flat_jump_noshape_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Landing reward only: no shaping."""
  cfg = caltech_c1_flat_jump_env_cfg(play=play)
  del cfg.rewards["jump_shaping"]
  return cfg


def caltech_c1_flat_jump_parabola_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Shaping replaced by tracking the commanded ballistic path in flight."""
  cfg = caltech_c1_flat_jump_noshape_env_cfg(play=play)
  cfg.rewards["jump_parabola"] = RewardTermCfg(
    func=jump.jump_parabola,
    weight=JUMP_PARABOLA_WEIGHT,
    params={"command_name": "jump", "std": 0.05},
  )
  return cfg


# Minimum liftoff (2026-12-09): the pilot at iteration 1200 counted running-
# stride flights (apex 0-2 cm) as the jump, using up the command. Here a flight
# counts only if v_z^2 / 2g >= 3 cm at liftoff.
JUMP_MIN_RISE = 0.03


def caltech_c1_flat_jump_minrise_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = caltech_c1_flat_jump_env_cfg(play=play)
  jump_cmd = cfg.commands["jump"]
  assert isinstance(jump_cmd, jump.JumpCommandCfg)
  jump_cmd.min_rise = JUMP_MIN_RISE
  return cfg


# CoM height (2026-12-09, user's choice): the command is the whole robot's
# centre-of-mass apex above the ground instead of the base's rise above its
# liftoff height, which leg extension in flight could inflate. Walking CoM is
# 0.64-0.66 m at 1-2 m/s and 0.57 m standing (pilot policy, logs probe), so
# 0.70-0.90 m keeps the old 0.05-0.25 m of rise above walking CoM.
JUMP_COM_HEIGHT_RANGE = (0.70, 0.90)


def with_com_height(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  jump_cmd = cfg.commands["jump"]
  assert isinstance(jump_cmd, jump.JumpCommandCfg)
  jump_cmd.height_ref = "com_ground"
  jump_cmd.height_range = JUMP_COM_HEIGHT_RANGE
  return cfg


# New jump controller (2026-12-09, user's design; see run_record "_jumpnew_"):
# CoM-height jumps with a flexible 1.2 s takeoff window and an early-takeoff
# incentive, jumps every 5-10 s, recovery flag for the symmetry mask.
JUMP_NEW_PERIOD = (5.0, 10.0)
JUMP_NEW_TAKEOFF_S = 1.2
JUMP_NEW_EARLY_TAU = 2.0
JUMP_NEW_RECOVERY_S = 1.0
# Knee heat (user, 2026-12-09, for thermal headroom at -1..1 m/s; chosen over
# an RMS-torque constraint and a knee-angle constraint): -w * s(v) * sum over
# knees (tau / 43 N*m)^2, s(v) = max(0, 1 - |vx| / 2 m/s). CaP final1 s7 knees
# run ~0.8 of rating at low speed (sum ~1.3), so w = 0.15 costs ~0.2 per step,
# ~20% of perfect tracking; halving the heat halves the cost.
KNEE_HEAT_WEIGHT = -0.15
# Height curriculum (user, 2026-12-09): rises up to 0.40 m above walking CoM
# (~0.65 m), i.e. CoM apex 0.70 m to 1.05 m; the upper bound grows by 0.05 m
# every 500 iterations from when jumps start (iteration 1000) to 4000.
JUMP_NEW_HEIGHT_STAGES = tuple(
  ((1000 + 500 * k) * 24, 0.70, round(0.75 + 0.05 * k, 2)) for k in range(7)
)


def caltech_c1_flat_jump_new_env_cfg(
  play: bool = False, reward: str = "shaping"
) -> ManagerBasedRlEnvCfg:
  base = {
    "shaping": caltech_c1_flat_jump_env_cfg,
    "noshape": caltech_c1_flat_jump_noshape_env_cfg,
    "parabola": caltech_c1_flat_jump_parabola_env_cfg,
  }[reward]
  cfg = with_com_height(base(play=play))
  jump_cmd = cfg.commands["jump"]
  assert isinstance(jump_cmd, jump.JumpCommandCfg)
  jump_cmd.min_rise = JUMP_MIN_RISE
  jump_cmd.resampling_time_range = JUMP_NEW_PERIOD
  jump_cmd.max_takeoff_s = JUMP_NEW_TAKEOFF_S
  jump_cmd.early_tau = JUMP_NEW_EARLY_TAU
  jump_cmd.recovery_s = JUMP_NEW_RECOVERY_S
  if play:  # full range when playing or evaluating
    jump_cmd.height_range = (0.70, JUMP_NEW_HEIGHT_STAGES[-1][2])
  else:
    jump_cmd.height_range = JUMP_NEW_HEIGHT_STAGES[0][1:]
    jump_cmd.height_stages = JUMP_NEW_HEIGHT_STAGES
  cfg.observations["critic"].terms["jump_recovery"] = ObservationTermCfg(
    func=jump.jump_recovery, params={"command_name": "jump"}
  )
  cfg.rewards["knee_heat"] = RewardTermCfg(
    func=jump.knee_heat,
    weight=KNEE_HEAT_WEIGHT,
    params={"rated_torque": RATED_TORQUE, "fast_speed": 2.0},
  )
  return cfg


MOTOR_HEAT_ALL_WEIGHT = -0.1


# Symmetry fine-tune (2026-12-09 night): resume JumpNew-NoShape s2 from
# model_5000 with a swing-symmetry constraint. The env step counter restarts at
# 0 on resume, so every step-based curriculum is fixed at its final value:
# commands -2..5 m/s, jumps on from step 0 at 0.70-1.05 m.
def caltech_c1_flat_jump_symft_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = caltech_c1_flat_jump_new_env_cfg(play=play, reward="noshape")
  jump_cmd = cfg.commands["jump"]
  assert isinstance(jump_cmd, jump.JumpCommandCfg)
  jump_cmd.start_step = 0
  jump_cmd.height_range = (0.70, JUMP_NEW_HEIGHT_STAGES[-1][2])
  jump_cmd.height_stages = ()
  if not play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-2.0, 5.0)
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": (-2.0, 5.0)}
    ]
  # All-motor heat instead of knee heat (user, 2026-12-09 ~23:45): knee_heat
  # moved the load to the hips (hip RMS ~0.95 of rating at 0.5-1 m/s, total
  # torque^2 ~40% higher than walking CaP). Weight 0.1 keeps the cost near the
  # knee term's ~20% of tracking at the current all-motor load (sum ~2.1).
  del cfg.rewards["knee_heat"]
  cfg.rewards["motor_heat"] = RewardTermCfg(
    func=jump.motor_heat,
    weight=MOTOR_HEAT_ALL_WEIGHT,
    params={"rated_torque": RATED_TORQUE, "fast_speed": 2.0},
  )
  return cfg

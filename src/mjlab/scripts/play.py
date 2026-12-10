"""Script to play RL agent with RSL-RL."""

import os
import socketserver
import sys
import threading
import time as _time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts._cli import maybe_print_top_level_help
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommand
from mjlab.tasks.velocity.mdp.jump import JumpCommand
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.native import keys
from mjlab.viewer.viser.viewer import CheckpointManager, format_time_ago


def _parse_wandb_dt(value: str | datetime) -> datetime:
  """Parse a W&B datetime string (or pass through a datetime object)."""
  if isinstance(value, str):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
  return value


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  registry_name: str | None = None
  wandb_run_path: str | None = None
  wandb_checkpoint_name: str | None = None
  """Optional checkpoint name within the W&B run to load (e.g. 'model_4000.pt')."""
  checkpoint_file: str | None = None
  motion_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  teleop_port: int | None = None
  """Also accept teleop keys from teleop_keys.py / teleop_hold.py on this
  localhost TCP port (for the viser viewer, which has no keyboard input). The
  robot then starts standing still with random jumps off; M restores the
  task's sampled commands."""
  no_terminations: bool = False
  """Disable all termination conditions (useful for viewing motions with dummy agents)."""
  log_root: str = "logs/rsl_rl"
  """Root directory under which experiment logs are written."""

  # Internal flag used by demo script.
  _demo_mode: tyro.conf.Suppress[bool] = False


def run_play(task_id: str, cfg: PlayConfig):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in env_cfg.commands and isinstance(
    env_cfg.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task and cfg._demo_mode:
    # Demo mode: use uniform sampling to see more diversity with num_envs > 1.
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.sampling_mode = "uniform"

  if is_tracking_task:
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check for local motion file first (works for both dummy and trained modes).
    if cfg.motion_file is not None and Path(cfg.motion_file).exists():
      print(f"[INFO]: Using local motion file: {cfg.motion_file}")
      motion_cmd.motion_file = cfg.motion_file
    elif DUMMY_MODE:
      if not cfg.registry_name:
        raise ValueError(
          "Tracking tasks require either:\n"
          "  --motion-file /path/to/motion.npz (local file)\n"
          "  --registry-name your-org/motions/motion-name (download from WandB)"
        )
      # Check if the registry name includes alias, if not, append ":latest".
      registry_name = cfg.registry_name
      if ":" not in registry_name:
        registry_name = registry_name + ":latest"
      import wandb

      api = wandb.Api()
      artifact = api.artifact(registry_name)
      motion_cmd.motion_file = str(Path(artifact.download()) / "motion.npz")
    else:
      if cfg.motion_file is not None:
        print(f"[INFO]: Using motion file from CLI: {cfg.motion_file}")
        motion_cmd.motion_file = cfg.motion_file
      else:
        import wandb

        api = wandb.Api()
        if cfg.wandb_run_path is None and cfg.checkpoint_file is not None:
          raise ValueError(
            "Tracking tasks require `motion_file` when using `checkpoint_file`, "
            "or provide `wandb_run_path` so the motion artifact can be resolved."
          )
        if cfg.wandb_run_path is not None:
          wandb_run = api.run(str(cfg.wandb_run_path))
          art = next(
            (a for a in wandb_run.used_artifacts() if a.type == "motions"), None
          )
          if art is None:
            raise RuntimeError("No motion artifact found in the run.")
          motion_cmd.motion_file = str(Path(art.download()) / "motion.npz")

  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    log_root_path = (Path(cfg.log_root) / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      if cfg.wandb_run_path is None:
        raise ValueError(
          "`wandb_run_path` is required when `checkpoint_file` is not provided."
        )
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
      )
      # Extract run_id and checkpoint name from path for display.
      run_id = resume_path.parent.name
      checkpoint_name = resume_path.name
      cached_str = "cached" if was_cached else "downloaded"
      print(
        f"[INFO]: Loading checkpoint: {checkpoint_name} (run: {run_id}, {cached_str})"
      )
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)

  # Build checkpoint manager for hot-swapping checkpoints in the viewer.
  ckpt_manager: CheckpointManager | None = None
  if TRAINED_MODE and resume_path is not None:
    _ckpt_runner = runner  # pyright: ignore[reportPossiblyUnboundVariable]

    def _reload_policy(path: str):
      _ckpt_runner.load(
        path,
        load_cfg={"actor": True},
        strict=True,
        map_location=device,
      )
      return _ckpt_runner.get_inference_policy(device=device)

    if cfg.wandb_run_path is None:
      ckpt_dir = resume_path.parent

      def fetch_available_local() -> list[tuple[str, str]]:
        now = _time.time()
        entries: list[tuple[str, str, int]] = []
        for f in sorted(ckpt_dir.glob("*.pt")):
          try:
            step = int(f.stem.split("_")[1])
          except (IndexError, ValueError):
            step = 0
          ago = format_time_ago(int(now - f.stat().st_mtime))
          entries.append((f.name, ago, step))
        entries.sort(key=lambda x: x[2])
        return [(name, t) for name, t, _ in entries]

      ckpt_manager = CheckpointManager(
        current_name=resume_path.name,
        fetch_available=fetch_available_local,
        load_checkpoint=lambda name: _reload_policy(str(ckpt_dir / name)),
      )
    else:
      import wandb

      api = wandb.Api()
      run_path = str(cfg.wandb_run_path)
      wandb_run = api.run(run_path)
      _log_root = log_root_path  # pyright: ignore[reportPossiblyUnboundVariable]

      def fetch_available_wandb() -> list[tuple[str, str]]:
        wandb_run.load()
        now = datetime.now(tz=timezone.utc)
        entries: list[tuple[str, str, int]] = []
        for f in wandb_run.files():
          if not f.name.endswith(".pt"):
            continue
          try:
            step = int(f.name.split("_")[1].split(".")[0])
          except (IndexError, ValueError):
            step = 0
          ago = format_time_ago(
            int((now - _parse_wandb_dt(f.updated_at)).total_seconds())
          )
          entries.append((f.name, ago, step))
        entries.sort(key=lambda x: x[2])
        return [(name, t) for name, t, _ in entries]

      ckpt_manager = CheckpointManager(
        current_name=resume_path.name,
        fetch_available=fetch_available_wandb,
        load_checkpoint=lambda name: _reload_policy(
          str(get_wandb_checkpoint_path(_log_root, Path(run_path), name)[0])
        ),
        run_name=_parse_wandb_dt(wandb_run.created_at).strftime("%Y-%m-%d_%H-%M-%S"),
        run_url=wandb_run.url,
        run_status=wandb_run.state,
      )

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  teleop = velocity_keys(env)
  if cfg.teleop_port is not None:
    if teleop is None:
      print("[teleop] task has no velocity command; --teleop-port ignored")
    else:
      teleop.start_manual()
      serve_teleop_keys(teleop, cfg.teleop_port)
  if resolved_viewer == "native":
    key_cb = None
    if teleop is not None:
      handler = teleop

      def key_cb(key: int) -> None:
        handler.key(key)

    NativeMujocoViewer(env, policy, key_callback=key_cb).run()
  elif resolved_viewer == "viser":
    ViserPlayViewer(env, policy, checkpoint_manager=ckpt_manager).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  env.close()


def serve_teleop_keys(teleop: "Teleop", port: int) -> None:
  """Serve teleop on 127.0.0.1:port in a background thread. Each line a client
  sends is a key code (GLFW numbering, as in mjlab.viewer.native.keys) for a
  single press, or "down <code>" / "up <code>" for press and release (hold to
  accelerate). The reply line says what changed (empty if nothing). Localhost
  only; reach it over SSH."""

  class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
      for line in self.rfile:
        parts = line.decode().split()
        try:
          if len(parts) == 2 and parts[0] in ("down", "up"):
            msg = teleop.hold(int(parts[1]), pressed=parts[0] == "down")
          else:
            msg = teleop.key(int(parts[0]))
        except (ValueError, IndexError):
          msg = "bad message"
        self.wfile.write(((msg or "") + "\n").encode())

  server = socketserver.ThreadingTCPServer(("127.0.0.1", port), Handler)
  server.daemon_threads = True
  threading.Thread(target=server.serve_forever, daemon=True).start()
  print(
    f"[teleop] keys on 127.0.0.1:{port}: src/mjlab/scripts/teleop_keys.py (press)"
    " or teleop_hold.py (hold to accelerate)"
  )


VX_STEP = 0.25  # m/s per key press
JUMP_STEP = 0.05  # m per key press
HOLD_ACCEL = 1.0  # m/s^2 while an arrow is held
RELEASE_DECEL = 0.5  # m/s^2 toward 0 when neither (or both) is held
VX_LIMITS = (-2.0, 5.0)  # the trained command range
RAMP_HZ = 50.0


class Teleop:
  """Keyboard teleop for velocity tasks. Single presses (native viewer,
  teleop_keys.py): Up/Down (or W/S) change the forward speed command by
  VX_STEP, X sets it to 0, M hands control back to the task's sampled
  commands; jump tasks also get J (jump now at the set height; stops random
  jumps) and [ / ] (height -/+ JUMP_STEP). Press/release events
  (teleop_hold.py; D/Right/Up/W forward, A/Left/Down/S back, Space jump): while
  a forward key is held the command accelerates at HOLD_ACCEL, a back key at
  -HOLD_ACCEL; with neither (or both) held it returns to 0 at RELEASE_DECEL.
  The ramp runs on wall-clock time in a background thread and starts with the
  first press/release event. Keys never override the viewer's sliders: while
  Twist > Enable is on, the sliders drive."""

  UP = (keys.KEY_UP, keys.KEY_W)
  DOWN = (keys.KEY_DOWN, keys.KEY_S)

  def __init__(self, term: UniformVelocityCommand, jump: JumpCommand | None):
    self.term, self.jump = term, jump
    self.vx = 0.0
    self.height = 0.15
    if jump is not None:  # start mid-range, in the task's own height terms
      lo, hi = jump.height_limits()
      self.height = round((lo + hi) / 2, 2)
    self.held: set[int] = set()
    self.ramping = False
    self._lock = threading.Lock()

  def start_manual(self) -> None:
    """Stand still with random jumps off until the first key or slider (for
    demos); M brings back the task's sampled commands and random jumps."""
    with self._lock:
      self.vx = 0.0
      self.term.manual_command = (0.0, 0.0, 0.0)
      if self.jump is not None:
        self.jump.manual_only = True
    self.say("manual control: standing still, random jumps off (M for sampled)")

  @staticmethod
  def say(msg: str) -> str:
    print(f"[teleop] {msg}")
    return msg

  def key(self, key: int) -> str | None:
    """Apply one key press; returns what changed (None for unbound keys)."""
    jump = self.jump
    jump_keys = (keys.KEY_J, keys.KEY_LEFT_BRACKET, keys.KEY_RIGHT_BRACKET)
    if jump is None and key in jump_keys:
      return self.say("no jump command in this task (load a jump checkpoint)")
    with self._lock:
      if jump is not None and key == keys.KEY_J:
        jump.manual_only = True
        jump.manual_trigger = self.height
        return self.say(f"jump {self.height:.2f} m")
      if jump is not None and key in (keys.KEY_LEFT_BRACKET, keys.KEY_RIGHT_BRACKET):
        step = JUMP_STEP if key == keys.KEY_RIGHT_BRACKET else -JUMP_STEP
        lo, hi = jump.height_limits()
        self.height = min(max(self.height + step, lo), hi)
        return self.say(f"jump height {self.height:.2f} m")
      if key in self.UP:
        self.vx += VX_STEP
      elif key in self.DOWN:
        self.vx -= VX_STEP
      elif key == keys.KEY_X:
        self.vx = 0.0
      elif key == keys.KEY_M:
        self.ramping = False
        self.held.clear()
        self.term.manual_command = None
        if jump is not None:
          jump.manual_only = False
        return self.say("sampled commands")
      else:
        return None
      self.term.manual_command = (self.vx, 0.0, 0.0)
      return self.say(f"vx command {self.vx:+.2f} m/s")

  def hold(self, key: int, pressed: bool) -> str | None:
    """A press or release of a forward key (UP: Up/W; the laptop client also
    sends it for D/Right) or back key (DOWN: Down/S; also A/Left) for
    hold-to-accelerate;
    other keys act as single presses on press."""
    if key not in self.UP + self.DOWN:
      return self.key(key) if pressed else None
    with self._lock:
      (self.held.add if pressed else self.held.discard)(key)
      if not self.ramping:
        self.ramping = True
        self.term.manual_command = (self.vx, 0.0, 0.0)
        threading.Thread(target=self._ramp, daemon=True).start()
    return (
      f"{'pressed' if pressed else 'released'}"
      f" {'forward' if key in self.UP else 'backward'}"
    )

  def step(self, dt: float) -> None:
    """Advance the hold-to-accelerate command by dt seconds. While the
    viewer's sliders are enabled they drive the robot: the keys are ignored
    and the ramp follows the slider, so disabling them continues from there."""
    with self._lock:
      if getattr(self.term, "joystick_active", False):
        self.vx = float(self.term.vel_command_b[0, 0])
        return
      up = any(k in self.held for k in self.UP)
      down = any(k in self.held for k in self.DOWN)
      if up != down:
        self.vx += (HOLD_ACCEL if up else -HOLD_ACCEL) * dt
      else:
        dv = RELEASE_DECEL * dt
        self.vx = (
          0.0 if abs(self.vx) <= dv else self.vx - dv * (1 if self.vx > 0 else -1)
        )
      self.vx = min(max(self.vx, VX_LIMITS[0]), VX_LIMITS[1])
      if self.ramping:
        self.term.manual_command = (self.vx, 0.0, 0.0)

  def _ramp(self) -> None:
    last = _time.monotonic()
    while self.ramping:
      _time.sleep(1.0 / RAMP_HZ)
      now = _time.monotonic()
      self.step(now - last)
      last = now


def velocity_keys(env) -> Teleop | None:
  """A Teleop for the env's velocity command (and jump command, if any)."""
  commands = env.unwrapped.command_manager
  if "twist" not in commands.active_terms:
    return None
  term = commands.get_term("twist")
  if not isinstance(term, UniformVelocityCommand):
    return None
  jump = None
  if "jump" in commands.active_terms:
    jump = commands.get_term("jump")
    assert isinstance(jump, JumpCommand)
  print("[teleop] Up/W faster, Down/S slower, X stop, M sampled commands")
  if jump is not None:
    print("[teleop] J jump, [ / ] jump height")
  return Teleop(term, jump)


def main():
  maybe_print_top_level_help("play")

  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()

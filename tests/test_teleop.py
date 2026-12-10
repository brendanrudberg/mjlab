"""Hold-to-accelerate teleop (play.Teleop): the speed ramp."""

from types import SimpleNamespace

import pytest

from mjlab.scripts.play import HOLD_ACCEL, RELEASE_DECEL, Teleop
from mjlab.viewer.native import keys


def _run(t: Teleop, seconds: float, dt: float = 0.01) -> None:
  for _ in range(round(seconds / dt)):
    t.step(dt)


def test_hold_accelerates_and_release_decays_to_zero():
  term = SimpleNamespace(manual_command=None)
  t = Teleop(term, None)  # type: ignore[arg-type]
  t.ramping = True  # as after the first hold event, without the thread
  t.held.add(keys.KEY_UP)
  _run(t, 1.0)
  assert t.vx == pytest.approx(HOLD_ACCEL * 1.0)
  assert term.manual_command == (t.vx, 0.0, 0.0)
  t.held.clear()
  _run(t, 1.0)
  assert t.vx == pytest.approx(1.0 - RELEASE_DECEL)
  _run(t, 3.0)
  assert t.vx == 0.0  # stops at 0, no overshoot
  t.held.add(keys.KEY_S)
  _run(t, 1.5)
  assert t.vx == pytest.approx(-1.5)
  t.held.add(keys.KEY_UP)  # both held: decelerate toward 0
  _run(t, 1.0)
  assert t.vx == pytest.approx(-1.0)


def test_speed_is_clamped_to_the_trained_range():
  t = Teleop(SimpleNamespace(manual_command=None), None)  # type: ignore[arg-type]
  t.ramping = True
  t.held.add(keys.KEY_W)
  _run(t, 10.0)
  assert t.vx == 5.0


def test_sliders_override_keys_and_the_ramp_follows_them():
  import torch

  term = SimpleNamespace(
    manual_command=None, joystick_active=True, vel_command_b=torch.tensor([[1.5, 0, 0]])
  )
  t = Teleop(term, None)  # type: ignore[arg-type]
  t.ramping = True
  t.held.add(keys.KEY_UP)
  _run(t, 1.0)
  assert t.vx == 1.5 and term.manual_command is None  # keys ignored
  term.joystick_active = False  # sliders off: continue from the slider's value
  _run(t, 0.5)
  assert t.vx == pytest.approx(2.0) and term.manual_command == (t.vx, 0.0, 0.0)


def test_joystick_active_reads_the_viewer_checkbox():
  from mjlab.tasks.velocity.mdp import UniformVelocityCommand

  term = UniformVelocityCommand.__new__(UniformVelocityCommand)
  term._joystick_enabled = None
  assert term.joystick_active is False
  for value in (True, False):
    term._joystick_enabled = SimpleNamespace(value=value)
    assert term.joystick_active is value


def test_jump_keys_explain_themselves_on_a_walking_task():
  t = Teleop(SimpleNamespace(manual_command=None), None)  # type: ignore[arg-type]
  for k in (keys.KEY_J, keys.KEY_LEFT_BRACKET, keys.KEY_RIGHT_BRACKET):
    msg = t.key(k)
    assert msg is not None and "no jump command" in msg


def test_start_manual_stands_still_with_random_jumps_off():
  term = SimpleNamespace(manual_command=None)
  jump = SimpleNamespace(
    manual_only=False, height_limits=lambda: (0.70, 1.05), manual_trigger=None
  )
  t = Teleop(term, jump)  # type: ignore[arg-type]
  t.start_manual()
  assert term.manual_command == (0.0, 0.0, 0.0) and jump.manual_only
  t.key(keys.KEY_M)
  assert term.manual_command is None and not jump.manual_only

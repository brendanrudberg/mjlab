"""Outcome bookkeeping of the push-recovery test (push_eval.analyze)."""

import importlib.util
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).parents[1] / "src/mjlab/scripts/push_eval.py"
_spec = importlib.util.spec_from_file_location("push_eval", _PATH)
assert _spec is not None and _spec.loader is not None
push_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(push_eval)

DT, PUSH, WINDOW, AVG = 0.02, 200, 150, 12


def _rollout(cmd: float = 1.0):
  steps = PUSH + WINDOW
  vx = torch.full((steps, 4), cmd)
  done = torch.zeros(steps, 4, dtype=torch.bool)
  # 0: unaffected. 1: knocked 1 m/s off for 1 s, then back.
  vx[PUSH : PUSH + 50, 1] = cmd + 1.0
  # 2: falls 0.5 s after the push. 3: fell before the push.
  done[PUSH + 25, 2] = True
  done[100, 3] = True
  return vx, done


def test_analyze_outcomes():
  vx, done = _rollout()
  o = push_eval.analyze(vx, done, 1.0, PUSH, WINDOW, AVG, DT)
  assert o["included"].tolist() == [True, True, True, False]
  assert o["fell"].tolist() == [False, False, True, False]
  assert o["recovered"].tolist() == [True, True, False, False]
  # Unaffected: the first average that lies entirely after the push.
  assert o["recovery_s"][0] == pytest.approx((AVG - 1) * DT)
  # Knocked off for 50 steps: back once the trailing average clears 0.2 m/s.
  assert 50 * DT <= o["recovery_s"][1] <= (50 + AVG) * DT


def test_largest_survived_counts_out_from_the_smallest_push():
  ok = {p: 0.0 for p in push_eval.PUSHES}
  rates = {0.0: dict(ok), 1.0: {**ok, 1.0: 0.10, 1.5: 0.0}}
  # 1.5 forward looks fine but 1.0 failed at one command, so forward stops at 0.5.
  assert push_eval.largest_survived(rates) == {"forward": 0.5, "backward": 1.5}

"""Gait statistics reported for every C1 method (compare_policies.gait_stats)."""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).parents[1] / "src/mjlab/scripts/compare_policies.py"
_spec = importlib.util.spec_from_file_location("compare_policies", _PATH)
assert _spec is not None and _spec.loader is not None
compare_policies = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_policies)


def test_gait_stats_shares_and_symmetry():
  counts = compare_policies.GaitCounts(
    viol={"base_pitch": 5, "foot_slip": 0},
    n=100,
    flight=30,
    swing=([torch.tensor([0.40, 0.40])], [torch.tensor([0.30, 0.30])]),
  )
  s = compare_policies.gait_stats(counts)
  assert s["violations"] == {"base_pitch": 0.05, "foot_slip": 0.0}
  assert s["flight"] == pytest.approx(0.30)
  # |0.40 - 0.30| / 0.35
  assert s["swing_si"] == pytest.approx(0.1 / 0.35)


def test_gait_stats_without_swings_is_nan():
  s = compare_policies.gait_stats(compare_policies.GaitCounts(viol={}, n=50))
  assert math.isnan(s["swing_si"]) and s["flight"] == 0.0

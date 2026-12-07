"""The pre-registered scoring and selection rule in sweep_eval.py."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).parents[1] / "src/mjlab/scripts/sweep_eval.py"
_spec = importlib.util.spec_from_file_location("sweep_eval", _PATH)
assert _spec is not None and _spec.loader is not None
sweep_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep_eval)


def _record(top_fwd: float, top_back: float, err: float, falls: int) -> dict:
  """A run that tracks every command it can reach and saturates beyond."""
  per = {}
  for c in sweep_eval.CMDS:
    vx = min(c, top_fwd) if c >= 0 else max(c, top_back)
    per[str(c)] = {
      "vx": vx,
      "err": abs(c - vx) + err,
      "falls": falls,
      "violations": {"base_pitch": 0.1 * err, "foot_slip": 0.0},
      "flight": 0.5 if c >= 3.0 else 0.1,
      "swing_si": float("nan") if c == 0.0 else 0.05,
      "balance": 0.95,
    }
  return {"envs": 64, "per_command": per}


def test_scored_commands_stop_at_the_fastest_run():
  slow, fast = _record(2.2, -1.4, 0.1, 0), _record(3.6, -2.0, 0.1, 0)
  assert sweep_eval.top_speeds(fast) == (-2.0, 3.6)
  cmds = sweep_eval.scored_commands([slow, fast])
  assert cmds[0] == -2.0 and cmds[-1] == 3.5  # 4.0+ unreachable by anyone
  # Both runs are scored on the same commands; the slow one pays for 2.5-3.5.
  err_slow, _ = sweep_eval.score(slow, cmds)
  err_fast, _ = sweep_eval.score(fast, cmds)
  assert err_fast == pytest.approx(0.1) and err_slow > err_fast


def test_fall_rate_is_falls_per_robot_per_scored_command():
  run = _record(5.0, -2.0, 0.0, 1)
  _, rate = sweep_eval.score(run, sweep_eval.CMDS)
  assert rate == pytest.approx(1 / 64)


def test_selection_lowest_error_among_eligible_else_lowest_falls():
  settings = {0.01: (0.20, 0.0), 0.02: (0.10, 0.05), 0.05: (0.15, 0.005)}
  assert sweep_eval.select(settings) == 0.05  # 0.02 falls too often
  none_eligible = {0.01: (0.20, 0.30), 0.02: (0.10, 0.05)}
  assert sweep_eval.select(none_eligible) == 0.02  # lowest fall rate


def test_summary_writes_winners_for_final_runs(tmp_path, monkeypatch):
  import json

  import yaml

  monkeypatch.setattr(sweep_eval, "LOG_ROOT", tmp_path)
  runs = {
    ("cat", 0.02, 1): (3.0, 0.10, 0),
    ("cat", 0.05, 1): (3.0, 0.20, 0),
    ("vanilla", 0.01, 1): (3.6, 0.15, 0),
  }
  for (method, entropy, seed), (top, err, falls) in runs.items():
    d = tmp_path / f"2026-12-04_sweepX_{method}_ent{entropy}_s{seed}"
    d.mkdir()
    rec = {**_record(top, -2.0, err, falls), "method": method}
    rec |= {"entropy": entropy, "seed": seed, "run": d.name}
    (d / "sweep_eval_100.json").write_text(json.dumps(rec))
  sweep_eval.summary("sweepX", 100)

  out = yaml.safe_load((tmp_path / "sweepX_summary_100.yaml").read_text())
  assert out["winners"]["cat"]["entropy"] == 0.02
  assert out["winners"]["vanilla"]["entropy"] == 0.01
  assert out["scored_commands"][-1] == 3.5
  # Gait stats: the winning setting only (cat 0.05 would make this 0.015),
  # averaged over scored commands, NaN (no swings at 0 m/s) skipped.
  assert out["gait"]["cat"]["swing_si"] == pytest.approx(0.05)
  assert out["gait"]["cat"]["violations"]["base_pitch"] == pytest.approx(0.01)
  assert 0.1 < out["gait"]["vanilla"]["flight"] < 0.5


def test_unmeasured_commands_do_not_set_top_speeds():
  # A run whose robots all fell early at 2.5 m/s and up has NaN speed there.
  r = _record(top_fwd=4.0, top_back=-2.0, err=0.0, falls=0)
  for c in sweep_eval.CMDS:
    if c >= 2.5:
      r["per_command"][str(c)]["vx"] = float("nan")
  assert sweep_eval.top_speeds(r) == (-2.0, 2.0)


def test_penalized_setting_includes_its_penalty_weight(tmp_path, monkeypatch):
  import json

  import yaml

  monkeypatch.setattr(sweep_eval, "LOG_ROOT", tmp_path)
  # Same entropy; w = 3 tracks best, so penalized's winner is (0.02, 3).
  for label, err in (
    ("penalized", 0.3),
    ("penalized-w3", 0.1),
    ("penalized-w0.3", 0.2),
  ):
    d = tmp_path / f"2026-12-06_sweepY_{label}_ent0.02_s1"
    d.mkdir()
    rec = {**_record(3.0, -2.0, err, 0), "method": "penalized"}
    rec |= {"entropy": 0.02, "seed": 1, "run": d.name}
    (d / "sweep_eval_100.json").write_text(json.dumps(rec))
  sweep_eval.summary("sweepY", 100)
  out = yaml.safe_load((tmp_path / "sweepY_summary_100.yaml").read_text())
  assert out["winners"]["penalized"]["entropy"] == 0.02
  assert out["winners"]["penalized"]["penalty_weight"] == 3.0
  assert sorted(s["penalty_weight"] for s in out["settings"]) == [0.3, 1.0, 3.0]

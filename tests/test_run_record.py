"""run_record.py: method labels, task ids and decision notes from run names."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).parents[1] / "src/mjlab/scripts/run_record.py"
_spec = importlib.util.spec_from_file_location("run_record", _PATH)
assert _spec is not None and _spec.loader is not None
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)


@pytest.mark.parametrize(
  "name,task",
  [
    ("2026-12-06_23-03-25_final1_cat_ent0.05_s3", "Mjlab-Velocity-Flat-C1"),
    (
      "2026-12-08_16-33-11_dial_cat-p0.5_cat-p0.5_ent0.05_s3",
      "Mjlab-Velocity-Flat-C1-Pmax0.5",
    ),
    (
      "2026-12-06_21-52-51_sweep2_penalized-w3_ent0.0025_s1",
      "Mjlab-Velocity-Flat-C1-Penalized-W3",
    ),
    ("x_hinge_sweep_hinge-a0.1_ent0.0025_s1", "Mjlab-Velocity-Flat-C1-Hinge-A0.1"),
    (
      "x_swap_vanilla-prog_vanilla-prog_ent0.005_s3",
      "Mjlab-Velocity-Flat-C1-Vanilla-Prog",
    ),
    (
      "2026-11-20_14-22-40_cat-hwpen0.1_6e729b5_ent0.05",
      "Mjlab-Velocity-Flat-C1-HwPenalty",
    ),
    (
      "2026-11-24_11-36-56_vanilla_128a851_ent0.01",
      "Mjlab-Velocity-Flat-C1-Vanilla|Mjlab-Velocity-Flat-C1",
    ),
  ],
)
def test_task_from_run_name(name, task):
  assert rr.task_for(rr.label_of(name)) == task


def test_sweep_notes_match_most_specific_first():
  root = rr.LOG_ROOT
  arch = root / "archive_noactionrate" / "2026-12-05_23-37-49_sweep2_cat_ent0.005_s1"
  assert "option B" in rr.sweep_note(arch)["purpose"]
  assert "entropy sweep" in rr.sweep_note(root / "t_sweep2_cat_ent0.05_s1")["purpose"]
  assert "Final" in rr.sweep_note(root / "t_final1_cat_ent0.05_s3")["purpose"]


def test_env_yaml_rewards():
  text = "seed: 1\nrewards:\n  a:\n    func: f\n    weight: 2.0\n  b:\n    weight: -1\n"
  text += "terminations:\n  c:\n    weight: 9\n"
  assert rr.env_yaml_rewards(text) == (["a", "b"], [2.0, -1.0])


def test_all_runs_returns_run_folders(tmp_path, monkeypatch):
  run = tmp_path / "2026-12-06_x_final1_cat_ent0.05_s3"
  (run / "params").mkdir(parents=True)
  (run / "params" / "agent.yaml").write_text("seed: 3\n")
  monkeypatch.setattr(rr, "LOG_ROOT", tmp_path)
  assert rr.all_runs() == [run]

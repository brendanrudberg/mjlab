"""Write run_info.yaml into C1 run folders: every setting and decision behind a
run, reconstructed from the code it was trained with.

Usage:
  uv run src/mjlab/scripts/run_record.py <run_dir> [<run_dir> ...] [--force]
  uv run src/mjlab/scripts/run_record.py --all [--force]

params/env.yaml and params/agent.yaml already hold the env and PPO config, but
CaT's constraints, the penalty weight and mode, and the task id live in the
runner, which neither records. For each run this checks out the run's commit
in a temporary git worktree, applies the uncommitted diff saved in
git/mjlab.diff, and imports that code in a subprocess (dump mode) to read:
  - the task id and runner class; every constraint with its function, params,
    max_p and ramp; CaT's tau, ramp and start horizon; penalty weight and mode;
  - the reward terms (name, function, weight, params), checked against the
    run's own params/env.yaml;
plus the commit, whether it is on the remote, the blob hashes of the files
that define the method, the sweep's purpose and decision record (SWEEPS, with
the notebook date), and the selection outcome from any summary that scored
the run. Nothing is inferred from today's code.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

import yaml

LOG_ROOT = Path("logs/rsl_rl/c1_velocity")
RECORD = "run_info.yaml"

# Files whose content defines a C1 method; their blob hashes go in the record.
METHOD_FILES = (
  "src/mjlab/rl/cat.py",
  "src/mjlab/tasks/velocity/config/c1/__init__.py",
  "src/mjlab/tasks/velocity/config/c1/constraints_cfg.py",
  "src/mjlab/tasks/velocity/config/c1/env_cfgs.py",
  "src/mjlab/tasks/velocity/config/c1/rl_cfg.py",
  "src/mjlab/tasks/velocity/mdp/constraints.py",
  "src/mjlab/tasks/velocity/mdp/rewards.py",
  "src/mjlab/tasks/velocity/mdp/motor_overload.py",
  "src/mjlab/asset_zoo/robots/caltech_c1/c1_constants.py",
  "src/mjlab/scripts/c1_job.sh",
  "src/mjlab/scripts/sweep_eval.py",
  "src/mjlab/scripts/push_eval.py",
)

# Method label in the run name (c1_job.sh) -> task id. Labels are stable
# across commits; dump mode checks the task exists at the run's commit.
LABEL_TASKS = [
  (r"cat-hwpen.*", "Mjlab-Velocity-Flat-C1-HwPenalty"),
  (r"cat-p([0-9.]+)", "Mjlab-Velocity-Flat-C1-Pmax{0}"),
  (r"cat-m([0-9.]+)", "Mjlab-Velocity-Flat-C1-CatMatched{0}"),
  (r"cat", "Mjlab-Velocity-Flat-C1"),
  (r"penalized-w([0-9.]+)", "Mjlab-Velocity-Flat-C1-Penalized-W{0}"),
  (r"penalized-gauss", "Mjlab-Velocity-Flat-C1-Penalized-Gauss"),
  (r"penalized-cbf([0-9.]+)", "Mjlab-Velocity-Flat-C1-Penalized-Cbf{0}"),
  (r"penalized-jump", "Mjlab-Velocity-Flat-C1-Jump"),
  (r"penalized-jumpnoshape", "Mjlab-Velocity-Flat-C1-Jump-NoShape"),
  (r"penalized-jumpparabola", "Mjlab-Velocity-Flat-C1-Jump-Parabola"),
  (r"penalized-jumpland", "Mjlab-Velocity-Flat-C1-Jump-Land"),
  (r"penalized-jumpminrise", "Mjlab-Velocity-Flat-C1-Jump-MinRise"),
  (r"penalized-jcom", "Mjlab-Velocity-Flat-C1-JumpCom"),
  (r"penalized-jnew", "Mjlab-Velocity-Flat-C1-JumpNew"),
  (r"penalized-jnewnoshape", "Mjlab-Velocity-Flat-C1-JumpNew-NoShape"),
  (r"penalized-jnewparabola", "Mjlab-Velocity-Flat-C1-JumpNew-Parabola"),
  (r"penalized-jnewsym", "Mjlab-Velocity-Flat-C1-JumpNew-SymFT"),
  (r"penalized-jcomnoshape", "Mjlab-Velocity-Flat-C1-JumpCom-NoShape"),
  (r"penalized-jcomparabola", "Mjlab-Velocity-Flat-C1-JumpCom-Parabola"),
  (r"penalized-jcomland", "Mjlab-Velocity-Flat-C1-JumpCom-Land"),
  (r"penalized-jcomminrise", "Mjlab-Velocity-Flat-C1-JumpCom-MinRise"),
  (r"penalized", "Mjlab-Velocity-Flat-C1-Penalized"),
  (r"hinge-a([0-9.]+)", "Mjlab-Velocity-Flat-C1-Hinge-A{0}"),
  (r"vanilla-prog", "Mjlab-Velocity-Flat-C1-Vanilla-Prog"),
  # Before 2026-12-02 vanilla lived on branch planar-base, where it was the
  # Mjlab-Velocity-Flat-C1 task itself.
  (r"vanilla(-clock)?", "Mjlab-Velocity-Flat-C1-Vanilla|Mjlab-Velocity-Flat-C1"),
]

# Why each group of runs exists and what was decided around it. Keys are
# matched against the run folder name (first match wins). Dates point to
# notebook.md entries.
SWEEPS: list[tuple[str, dict]] = [
  (
    "archive_1env/",
    {
      "purpose": "Early C1 training, 2026-11-06 to 11-16.",
      "status": "invalid: trained with num_envs = 1 (mjlab default), found"
      " 2026-11-19; archived 2026-12-02.",
      "notebook": ["2026-11-19"],
    },
  ),
  (
    "_smoke_",
    {
      "purpose": "Smoke test of the train/eval/push pipeline before the Friday runs.",
      "status": "pipeline check only; found the push-test bug (12f308d).",
      "notebook": ["2026-12-06"],
    },
  ),
  (
    "archive_noactionrate/",
    {
      "purpose": "Runs under option B: no action-rate term in any method.",
      "status": "superseded: option B made CaT bang-bang (motors cut back"
      " 92-98% of the time); action_rate constraint restored 12d769e.",
      "notebook": ["2026-12-06"],
    },
  ),
  (
    "_arate-check_",
    {
      "purpose": "300-iteration check that restoring CaT's action_rate"
      " constraint (limit 120) removes the bang-bang actions.",
      "status": "confirmed: |da| 0.5 per step, no cut-back; option 1 adopted.",
      "notebook": ["2026-12-06"],
    },
  ),
  (
    "pilot2_",
    {
      "purpose": "CaT tracking-reward pilot: progress ratio vs Gaussian,"
      " with the action_rate constraint, 1 seed, 1500 iterations.",
      "status": "decision: CaT keeps the progress ratio (error 0.29 m/s,"
      " falls 6.9% vs Gaussian 0.31, 135%).",
      "notebook": ["2026-12-06"],
    },
  ),
  (
    "_sweep2_",
    {
      "purpose": "Per-method entropy sweep, seeds 1-2, 3500 iterations,"
      " scored by sweep_eval's pre-registered rule (2026-12-02).",
      "decisions": [
        "Selection rule fixed 2026-12-02: falls >= 1% ineligible, lowest"
        " tracking error wins, else lowest fall rate.",
        "Vanilla grid extended to 0.002, 0.001 after its winner sat at the"
        " edge (2026-12-06, post hoc).",
        "Edge rule written 2026-12-06 before CaT/penalized results; applied"
        " to penalized (0.0025, 0.001 added).",
        "Penalty-weight sweep (w = 0.3, 3) at penalized's winning entropy,"
        " written before penalized results (2026-12-06).",
      ],
      "summary": "sweep2_summary_3500.yaml",
      "notebook": ["2026-12-02", "2026-12-06"],
    },
  ),
  (
    "_final1_",
    {
      "purpose": "Final comparison: each method at its sweep2 winner, seeds"
      " 3-7, 5000 iterations, with the push test.",
      "decisions": [
        "Settings from sweep2_summary_3500.yaml winners.",
        "Statistics plan (2026-12-06): 95% bootstrap CIs over seeds, no p-values.",
      ],
      "summary": "final1_summary_5000.yaml",
      "notebook": ["2026-12-06", "2026-12-07"],
    },
  ),
  (
    "_long30k_",
    {
      "purpose": "Penalized at its final setting trained 30,000 iterations"
      " (seed 3) to test whether longer training raises top speed.",
      "status": "result: top speed unchanged, tracking worse at low speeds;"
      " GPU training not bit-reproducible (differs from final1 s3 at 5000).",
      "notebook": ["2026-12-07"],
    },
  ),
  (
    "_dial_",
    {
      "purpose": "Trade-off dials: CaT soft max_p (0.1, 0.5) and penalized"
      " w (0.3, 3, 10), seeds 3-7, 5000 iterations, each at its final1"
      " entropy, to compare the methods as curves for the method choice.",
      "notebook": ["2026-12-08"],
    },
  ),
  (
    "_hinge_sweep_",
    {
      "purpose": "Raw hinge penalty (alpha * sum max(0, c), no"
      " normalization; LoComposition arXiv 2606.15896) alpha sweep, seeds"
      " 1-2, 3500 iterations, penalized's entropy.",
      "summary": "hinge_sweep_summary_3500.yaml",
      "notebook": ["2026-12-08"],
    },
  ),
  (
    "_hinge_final_",
    {
      "purpose": "Hinge penalty at the hinge sweep's winning alpha, seeds"
      " 3-7, 5000 iterations.",
      "summary": "hinge_final_summary_5000.yaml",
      "notebook": ["2026-12-08"],
    },
  ),
  (
    "_cbf_",
    {
      "purpose": "CaP (penalized, w = 1) with base_pitch and hip_bounds as"
      " control barrier function constraints, -(dh/dt + alpha * h), seeds"
      " 3-7, 5000 iterations, penalized's entropy; compared with final1"
      " penalized (crossing constraints, the alpha -> inf limit).",
      "decisions": [
        "Only base_pitch and hip_bounds converted: smooth state constraints"
        " with analytic dh/dt; the rest stay crossing constraints.",
        "First-order CBF as a penalty on the state (pitch has relative"
        " degree 2 to torque; a penalty needs no feasibility, so no HOCBF).",
        "alpha 10 and 20 chosen 2026-12-09 from logs/cbf/alpha_probe.py on"
        " final1 CaT s6 and penalized s7, before any CBF training.",
        "Scored on the original crossing constraints (sweep_eval uses"
        " c1_constraints()).",
      ],
      "notebook": ["2026-12-09"],
    },
  ),
  (
    "_jumppilot_",
    {
      "purpose": "First commanded-jump pilot: CaP (w = 1) on the jump task,"
      " one seed, 5000 iterations, penalized's entropy; jumps on from"
      " iteration 1000.",
      "decisions": [
        "Jump height = base apex above the base height at liftoff (ballistic,"
        " v_z^2 / 2g), commanded 0.05-0.25 m every 2-4 s.",
        "Landing reward 100 x exp(-(apex - h)^2 / 0.05^2) at touchdown, plus"
        " potential-based shaping 50 x (gamma Phi' - Phi), Phi = the same"
        " score of the predicted apex; Phi = 0 on terminal states.",
        "air_time_min, air_time_max, swing_clearance gated off from trigger"
        " to 0.3 s after touchdown; other constraints unchanged.",
        "Velocity command and tracking reward unchanged during jumps.",
        "Trained from scratch, not fine-tuned from a walking checkpoint.",
      ],
      "notebook": ["2026-12-09"],
    },
  ),
  (
    "_jumpvar_",
    {
      "purpose": "Jump variants, one change each from the jump pilot"
      " (Mjlab-Velocity-Flat-C1-Jump), seeds 1-2, 5000 iterations: no"
      " shaping; parabola tracking instead of shaping; plus a landing-force"
      " constraint. Also the pilot's task at seed 2.",
      "decisions": [
        "Parabola: exp(-(z - z_ref)^2 / 0.05^2) in flight, z_ref the"
        " ballistic path peaking at the commanded height, weight 6 (~2.0"
        " per 0.15 m jump, the landing reward's scale).",
        "Landing force: each foot's force <= 3 body weights (547 N),"
        " placeholder until the hardware limit is known; only inside the"
        " jump window; a CaP soft constraint like the others.",
        "MinRise added after the pilot's iteration-1200 checkpoint counted"
        " running-stride flights (apex 0-2 cm) as the jump: a flight is the"
        " jump's liftoff only if v_z^2 / 2g >= 0.03 m.",
        "Queued 2026-12-09 at the user's request, before the pilot's result.",
      ],
      "notebook": ["2026-12-09"],
    },
  ),
  (
    "_jumpcom_",
    {
      "purpose": "Jump variants with the command as the whole robot's"
      " centre-of-mass apex above the ground (0.70-0.90 m) instead of the"
      " base's rise above liftoff: JumpCom, -NoShape, -Parabola, -Land,"
      " -MinRise at seed 1 and -MinRise at seed 2; 5000 iterations,"
      " penalized's entropy.",
      "decisions": [
        "User's choice 2026-12-09: CoM height relative to ground level, not"
        " to takeoff height; base-height apex could be inflated by leg"
        " extension in flight.",
        "Range 0.70-0.90 m: walking CoM is 0.64-0.66 m at 1-2 m/s (0.57 m"
        " standing), so it keeps 0.05-0.25 m of rise above walking CoM.",
        "All five variants rather than only batch 1's best, since the"
        " ranking may change with the definition; min-rise (leading in"
        " batch 1 at iteration ~2300) gets a second seed. Run before the"
        " CBF comparison at the user's request.",
      ],
      "notebook": ["2026-12-09"],
    },
  ),
  (
    "_jumpnew_",
    {
      "purpose": "New jump controller design (user, 2026-12-09), replacing"
      " the queued CoM batch: CaP with mirror symmetry, a low-speed thermal"
      " constraint, CoM-height jumps with a flexible takeoff window, fewer"
      " jumps. Priority: smooth walking forward and backward. 3 seeds,"
      " 5000 iterations, penalized's entropy.",
      "decisions": [
        "Jump height = whole-robot CoM apex above the ground; liftoff counts"
        " only if CoM v_z^2/2g >= 0.03 m.",
        "Height curriculum (user): CoM apex 0.70 m to an upper bound growing"
        " 0.75 -> 1.05 m by 0.05 m every 500 iterations from 1000 to 4000"
        " (rises 0.05-0.40 m above ~0.65 m walking CoM). Eval at 0.75, 0.85,"
        " 0.95, 1.05 m.",
        "Flexible takeoff window 1.2 s (design A); landing score x"
        " exp(-t_takeoff / 2.0 s), a small incentive to take off early.",
        "Jumps every 5-10 s (was 2-4 s): at most ~27% of tracking reward per"
        " unit time, so jumping doesn't dominate the gait.",
        "Walking constraints (air time min/max, swing clearance) off only"
        " from liftoff to 0.3 s after touchdown; on while preparing.",
        "Mirror symmetry (L/R swap; mirror loss, coefficient 1.0, untuned),"
        " off from the jump command to 1.0 s after touchdown.",
        "Thermal headroom via a knee heat reward (user's choice, over an"
        " RMS-torque constraint and a knee-angle constraint): -0.15 * s(v) *"
        " sum over knees (tau / 43 N*m)^2, s(v) = max(0, 1 - |cmd vx| / 2"
        " m/s), off in jumps and recovery. CaP final1 s7 knees run ~0.8 of"
        " rating at low speed, so it costs ~20% of perfect tracking there."
        " A hand-weighted reward term, outside CaP's constraint form; jump"
        " controller only.",
        "Jump reward form (shaping / no shaping / parabola) picked from jump"
        " batch 1 by a rule fixed before its results: highest mean jump"
        " score, score = mean over jump_eval settings of landed share x"
        " exp(-(apex err / 0.05)^2).",
        "Landing-force constraint (each foot <= 3 body weights, 547 N,"
        " placeholder; inside the jump window) added at the user's request"
        " after batch 1: Jump-Land had the best jump score (0.257 vs"
        " 0.04-0.16), one seed. The first launch without it (20:31) was"
        " stopped at ~550 iterations and deleted.",
        "Reward form: no shaping (batch-1 rule: mean jump score 0.164 vs"
        " shaping 0.084, parabola 0.043; logs/jump/jumpnew_selection.txt).",
        "Several changes at once: a controller design, not an ablation.",
      ],
      "notebook": ["2026-12-09"],
    },
  ),
  (
    "_symft_",
    {
      "purpose": "Swing-symmetry + all-motor-heat fine-tune of the batch-2 jump"
      " controller (JumpNew-NoShape s2, model_5000), 1500 more iterations, for"
      " the demo.",
      "decisions": [
        "User (2026-12-09 ~23:30): batch 2's slow forward walk is lop-sided;"
        " the mirror loss was ~0.007, so the policy is already equivariant and"
        " the asymmetry is a symmetry-broken gait. Fix: a CaP constraint"
        " |last swing time L - R| <= 0.04 s while walking (|cmd| >= 0.1 m/s,"
        " not in a jump or its recovery).",
        "User (~23:45): knee_heat replaced by motor_heat over all four"
        " motors, -0.1 x max(0, 1 - |cmd vx|/2) x sum (tau/43)^2, off in jumps:"
        " hw_demand.py showed knee_heat moved the load to the hips (hips ~0.95"
        " of rating at 0.5-1 m/s; total torque^2 ~40% above walking CaP).",
        "Resumed, so the step counter restarts: curricula fixed at final"
        " values (commands -2..5 m/s, jumps from step 0 at 0.70-1.05 m);"
        " CaT ramp_steps = 1 (constraints at full strength).",
        "Swap rule, fixed before the run: replaces s2 for the demo only if"
        " walking swing asymmetry <= 0.15 at both -0.5 and +0.5 m/s and jump"
        " score >= 0.9 x s2's 0.826.",
        "Queued after lenient CaT max_p 0.001, before the optional lenient"
        " settings, to finish before 08:00.",
      ],
      "notebook": ["2026-12-09"],
    },
  ),
  (
    "_matched_",
    {
      "purpose": "Lenient CaT strength-matched to CaP: soft max_p ~ w / 1000"
      " (0.001 ~ w 1, 0.003 ~ w 3, 0.01 ~ w 10), seeds 3-7, 5000"
      " iterations, CaT's entropy; tests whether termination vs penalty"
      " matters at equal per-violation cost.",
      "decisions": [
        "Matching: CaT cost ~ max_p / (1 - gamma) = 250 max_p steps of"
        " reward (gamma 0.996); CaP cost 0.25 w steps. Approximate: CaT's"
        " cost scales with the state's value.",
        "Ramp starts at max_p / 5 (start_horizon = 5 / max_p), CaP's 5x"
        " span; CaT's default start p = 1/20 would ramp down for these max_p.",
      ],
      "notebook": ["2026-12-09"],
    },
  ),
  (
    "_swap_",
    {
      "purpose": "Tracking-reward swaps, one change each: penalized with"
      " vanilla's Gaussian term, vanilla with CaT's progress ratio; seeds"
      " 3-7, 5000 iterations.",
      "notebook": ["2026-12-08"],
    },
  ),
  (
    "",
    {
      "purpose": "Exploratory run from the per-branch phase (before the"
      " 2026-12-02 single-branch rebuild).",
      "status": "not part of the controlled comparison; methods differed in"
      " rewards, entropy, code and seed count.",
      "notebook": [
        "2026-11-19",
        "2026-11-20",
        "2026-11-22",
        "2026-11-23",
        "2026-11-24",
      ],
    },
  ),
]


# ---------------------------------------------------------------------------
# Dump mode: runs inside the run's own code (PYTHONPATH = worktree/src).
# ---------------------------------------------------------------------------


def _name(f) -> str:
  f = getattr(f, "func", f)
  return f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', repr(f))}"


def _plain(v):
  if isinstance(v, (str, int, float, bool)) or v is None:
    return v
  if isinstance(v, (list, tuple)):
    return [_plain(x) for x in v]
  if isinstance(v, dict):
    return {str(k): _plain(x) for k, x in v.items()}
  if callable(v):
    return _name(v)
  return repr(v)


def dump(task_choices: str) -> dict:
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks import registry

  tasks = set(registry.list_tasks()) if hasattr(registry, "list_tasks") else set()
  task = next((t for t in task_choices.split("|") if t in tasks), None)
  out: dict = {
    "task": task,
    "registered_c1_tasks": sorted(t for t in tasks if "C1" in t),
  }
  if task is None:
    out["error"] = f"none of {task_choices} registered at this commit"
    return out
  env_cfg = registry.load_env_cfg(task)
  out["rewards"] = {
    k: {"func": _name(r.func), "weight": r.weight, "params": _plain(r.params)}
    for k, r in env_cfg.rewards.items()
  }
  runner = registry.load_runner_cls(task)
  out["runner_class"] = None if runner is None else runner.__name__
  out["method_mechanism"] = "plain PPO (rewards only)"
  init = getattr(runner, "__init__", None)
  cells = {}
  if init is not None and getattr(init, "__closure__", None):
    cells = {
      n: c.cell_contents
      for n, c in zip(init.__code__.co_freevars, init.__closure__, strict=True)
    }
  if "constraints" in cells:
    from mjlab.rl import cat as cat_mod

    weight = cells.get("penalty_weight")
    hinge = bool(cells.get("hinge", False))
    out["method_mechanism"] = (
      "CaT: reward *= (1 - delta), dones = max(dones, delta)"
      if weight is None
      else (
        f"penalty: reward -= {weight:g} * sum max(0, c) * dt (raw hinge)"
        if hinge
        else f"penalty: reward -= {weight:g} * delta * dt"
      )
    )
    out["penalty_weight"] = weight
    out["penalty_mode"] = None if weight is None else ("hinge" if hinge else "delta")
    sym = cells.get("symmetry_cfg")
    out["symmetry_cfg"] = (
      None
      if sym is None
      else _plain({k: (_name(v) if callable(v) else v) for k, v in sym.items()})
    )
    sig = inspect.signature(cat_mod.CaT.__init__)
    kw = {
      k: p.default
      for k, p in sig.parameters.items()
      if p.default is not inspect.Parameter.empty
    }
    kw.update(cells.get("cat_kwargs") or {})
    out["cat_settings"] = _plain(kw)
    out["constraints"] = {
      k: {
        "func": _name(c.func),
        "params": _plain(c.params),
        "max_p": getattr(c, "max_p", None),
        "ramp": getattr(c, "ramp", None),
        "hard": getattr(c, "max_p", 0) >= 1.0,
        "gate": getattr(getattr(c, "gate", None), "__name__", None),
      }
      for k, c in cells["constraints"].items()
    }
  return out


# ---------------------------------------------------------------------------
# Driver.
# ---------------------------------------------------------------------------


def git(*args: str, cwd: str | Path = ".") -> str:
  return subprocess.run(
    ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
  ).stdout


def saved_git(run_dir: Path) -> tuple[str | None, str]:
  f = run_dir / "git" / "mjlab.diff"
  if not f.exists():
    return None, ""
  text = f.read_text()
  m = re.search(r"--- git commit ---\s*\n([0-9a-f]{40})", text)
  diff = text.split("--- git diff ---", 1)[1] if "--- git diff ---" in text else ""
  return (m.group(1) if m else None), diff.strip()


def label_of(name: str) -> str | None:
  # <time>_<sweep>_<label>_ent<e>_s<seed> or <time>_<label>_<commit>_ent<e>.
  # The label sits right before _ent (or _<commit>_ent), after any sweep name
  # that may itself contain a method word (hinge_sweep_hinge-a0.1_ent...).
  m = re.search(
    r"_((?:cat|vanilla|penalized|hinge)(?:-[a-z]+[0-9.]*)?)_(?:[0-9a-f]{7}_)?ent",
    name,
  )
  return m.group(1) if m else None


def task_for(label: str | None) -> str:
  if label is None:
    return "Mjlab-Velocity-Flat-C1"  # archive_1env: the CaT task of the time
  for pat, task in LABEL_TASKS:
    m = re.fullmatch(pat, label)
    if m:
      return task.format(*m.groups())
  raise ValueError(f"unknown method label {label}")


def sweep_note(run_dir: Path) -> dict:
  rel = str(run_dir.relative_to(LOG_ROOT)) + "/"
  for key, note in SWEEPS:
    if key in rel or (key.startswith("_") and key in "_" + run_dir.name + "_"):
      return note
  return SWEEPS[-1][1]


def selection(run_dir: Path, info: dict, note: dict) -> dict | None:
  if "summary" not in note:
    return None
  f = LOG_ROOT / note["summary"]
  if not f.exists():
    return {"summary": str(f), "status": "not yet written"}
  s = yaml.safe_load(f.read_text())
  win = s.get("winners", {}).get(info["method"])
  mine = next(
    (
      x
      for x in s.get("settings", [])
      if x["method"] == info["method"]
      and x["entropy"] == info["entropy"]
      and x.get("penalty_weight") == info.get("penalty_weight")
    ),
    None,
  )
  return {
    "summary": str(f),
    "scored_commands": [s["scored_commands"][0], s["scored_commands"][-1]],
    "this_setting": mine,
    "method_winner": win,
    "is_winner": bool(
      win
      and mine
      and win["entropy"] == mine["entropy"]
      and win.get("penalty_weight") == mine.get("penalty_weight")
    ),
  }


def run_info(run_dir: Path) -> dict:
  path = Path(__file__).with_name("sweep_eval.py")
  import importlib.util

  spec = importlib.util.spec_from_file_location("sweep_eval", path)
  assert spec is not None and spec.loader is not None
  se = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(se)
  try:
    return se.run_info(run_dir)
  except Exception:
    return {"method": None, "entropy": None, "seed": None, "penalty_weight": None}


_WORKTREES: dict[tuple[str, str], Path] = {}


def worktree(commit: str, diff: str, tmp: Path) -> Path:
  key = (commit, diff)
  if key not in _WORKTREES:
    wt = Path(tempfile.mkdtemp(prefix="wt", dir=tmp))
    wt.rmdir()
    git("worktree", "add", "--detach", "-q", str(wt), commit)
    _WORKTREES[key] = wt  # registered first, so it is removed even on failure
    if diff:
      patch = tmp / f"{wt.name}.diff"
      patch.write_text(diff + "\n")
      res = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", str(patch)],
        cwd=wt,
        capture_output=True,
        text=True,
      )
      if res.returncode != 0:
        raise RuntimeError(f"saved diff does not apply: {res.stderr.strip()[:500]}")
  return _WORKTREES[key]


def record(run_dir: Path, tmp: Path, force: bool) -> str:
  out_path = run_dir / RECORD
  if out_path.exists() and not force:
    return "exists"
  commit, diff = saved_git(run_dir)
  name = run_dir.name
  label = label_of(name)
  info = run_info(run_dir)
  note = sweep_note(run_dir)
  rec: dict = {
    "run": name,
    "run_dir": str(run_dir),
    "method_label": label,
    **{k: info.get(k) for k in ("method", "entropy", "seed", "penalty_weight")},
    "commit": commit,
    "uncommitted_diff": bool(diff),
    "commit_on_remote": None,
    "purpose": note.get("purpose"),
    "status": note.get("status"),
    "decisions": note.get("decisions", []),
    "notebook": note.get("notebook", []),
  }
  if commit:
    remote = git("branch", "-r", "--contains", commit).strip()
    tags = git("tag", "--contains", commit).split()
    pushed_tags = git("ls-remote", "--tags", "origin")
    rec["commit_on_remote"] = bool(remote) or any(
      f"refs/tags/{t}" in pushed_tags for t in tags
    )
    rec["method_file_blobs"] = {}
    for f in METHOD_FILES:
      try:
        rec["method_file_blobs"][f] = git("rev-parse", f"{commit}:{f}").strip()
      except subprocess.CalledProcessError:
        rec["method_file_blobs"][f] = None
    try:
      wt = worktree(commit, diff, tmp)
      res = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--dump", task_for(label)],
        env={
          "PYTHONPATH": str(wt / "src"),
          "PATH": "/usr/bin:/bin",
          "HOME": str(Path.home()),
        },
        cwd=wt,
        capture_output=True,
        text=True,
        timeout=600,
      )
      line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
      rec["code"] = (
        json.loads(line)
        if line.startswith("{")
        else {"error": (res.stderr or res.stdout)[-2000:]}
      )
    except Exception as e:  # noqa: BLE001
      rec["code"] = {"error": repr(e)}
  else:
    rec["code"] = {"error": "no git/mjlab.diff in run folder"}
  # Cross-check: the rewards the code defines vs the run's own env.yaml.
  env_yaml = run_dir / "params" / "env.yaml"
  if env_yaml.exists() and "rewards" in rec["code"]:
    names, weights = env_yaml_rewards(env_yaml.read_text())
    code_r = cast(dict, rec["code"]["rewards"])
    rec["env_yaml_rewards_match_code"] = sorted(names) == sorted(code_r) and sorted(
      weights
    ) == sorted(float(r["weight"]) for r in code_r.values())
  rec["selection"] = selection(run_dir, info, note) if info.get("method") else None
  out_path.write_text(yaml.safe_dump(rec, sort_keys=False, width=88))
  err = rec["code"].get("error")
  return "written" + (f" (code error: {str(err)[:120]})" if err else "")


def env_yaml_rewards(text: str) -> tuple[list[str], list[float]]:
  """Reward names and weights from a params/env.yaml (top-level rewards:)."""
  lines = text.splitlines()
  try:
    start = lines.index("rewards:")
  except ValueError:
    return [], []
  block = []
  for line in lines[start + 1 :]:
    if line and not line.startswith(" "):
      break
    block.append(line)
  body = "\n".join(block)
  names = re.findall(r"^  (\w+):\s*$", body, re.M)
  weights = [float(w) for w in re.findall(r"^    weight: (\S+)", body, re.M)]
  return names, weights


def all_runs() -> list[Path]:
  return sorted(
    p.parent.parent  # <run>/params/agent.yaml
    for p in LOG_ROOT.rglob("params/agent.yaml")
    if not p.parent.parent.name.startswith("eval_")
  )


def main() -> None:
  if len(sys.argv) == 3 and sys.argv[1] == "--dump":
    print(json.dumps(dump(sys.argv[2])))
    return
  parser = argparse.ArgumentParser()
  parser.add_argument("run_dirs", nargs="*", type=Path)
  parser.add_argument("--all", action="store_true")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args()
  runs = all_runs() if args.all else args.run_dirs
  with tempfile.TemporaryDirectory(dir=Path.cwd().parent) as tmp:
    try:
      for d in runs:
        print(f"{d.name}: {record(d, Path(tmp), args.force)}", flush=True)
    finally:
      for wt in _WORKTREES.values():
        git("worktree", "remove", "--force", str(wt))


if __name__ == "__main__":
  main()

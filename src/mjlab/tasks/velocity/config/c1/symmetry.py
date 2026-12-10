"""Left-right mirror symmetry for the planar C1 (2026-12-09), for rsl_rl's
Symmetry extension (Mittal et al., ICRA 2024).

The C1 moves in the sagittal plane, so mirroring swaps the left and right legs
and changes nothing else: base velocities, gravity and commands are unchanged,
joint terms swap L/R joints, per-foot terms swap feet. Used with the mirror
loss only (no data augmentation), so it asks pi(mirror(s)) = mirror(pi(s)):
both legs share one gait, the one the optimisation prefers.

Samples from a jump command until the recovery time after touchdown (critic
term "jump_recovery") mirror to themselves, so they add no mirror loss: jumps
and their recovery may be asymmetric. rsl_rl calls the function first with the
observations, then with the actions only, so the mask is kept from the first
call for the second.
"""

from __future__ import annotations

import torch

JOINT_TERMS = ("joint_pos", "joint_vel", "actions", "motor_load")
FOOT_TERMS = ("foot_height", "foot_air_time", "foot_contact", "foot_contact_forces")
_cache: dict = {}


def _joint_perm(names: list[str]) -> list[int]:
  def other(n: str) -> str:
    return ("R" + n[1:]) if n.startswith("L") else ("L" + n[1:])

  return [names.index(other(n)) for n in names]


def _group_perms(env) -> dict:
  base = env.unwrapped
  names = list(base.scene["robot"].joint_names)
  jperm = _joint_perm(names)
  om = base.observation_manager
  perms: dict[str, torch.Tensor] = {}
  recovery: int | None = None
  for group, terms in om.active_terms.items():
    idx: list[int] = []
    start = 0
    for term, dims in zip(terms, om.group_obs_term_dim[group], strict=True):
      n = int(torch.tensor(dims).prod())
      local = list(range(n))
      if term in JOINT_TERMS:
        local = jperm
      elif term in FOOT_TERMS:
        half = n // 2
        local = list(range(half, n)) + list(range(half))
      elif term == "jump_recovery" and group == "critic":
        recovery = start
      idx += [start + i for i in local]
      start += n
    perms[group] = torch.tensor(idx, device=base.device)
  return {
    "perms": perms,
    "actions": torch.tensor(jperm, device=base.device),
    "recovery": recovery,
  }


def mirror(env, obs=None, actions=None):
  """[original; mirrored] observations and/or actions (rsl_rl's contract)."""
  if "p" not in _cache:
    _cache["p"] = _group_perms(env)
  p = _cache["p"]
  obs_out = act_out = None
  if obs is not None:
    mirrored = obs.clone()
    perms: dict[str, torch.Tensor] = p["perms"]
    for group, perm in perms.items():
      if group in mirrored.keys():
        mirrored[group] = obs[group][:, perm]
    keep = None
    if p["recovery"] is not None and "critic" in obs.keys():
      keep = obs["critic"][:, p["recovery"]] > 0.5
      for group in perms:
        if group in mirrored.keys():
          mirrored[group][keep] = obs[group][keep]
    _cache["keep"] = keep
    obs_out = torch.cat([obs, mirrored], dim=0)
  if actions is not None:
    mirrored_a = actions[:, p["actions"]]
    keep = _cache.get("keep")
    if keep is not None and keep.shape[0] == actions.shape[0]:
      mirrored_a[keep] = actions[keep]
    act_out = torch.cat([actions, mirrored_a], dim=0)
  return obs_out, act_out

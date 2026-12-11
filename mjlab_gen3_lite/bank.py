"""The reset bank: a fixed pool of states that training episodes start from, and which
state each environment is in. The pool file is written by ``mjlab_gen3_lite.reset_states
--bank``; the two functions that connect this to the scene are in ``t1.py``.

Four families, equal shares of the pool:

    start      the arm at its reset pose, the cylinder standing in the start region:
               what an evaluation and the real arm start from
    reaching   the open gripper anywhere it can be in the tool box, the cylinder standing
               in the start region, untouched
    grasp      the cylinder held in the closed gripper, off the table
    near_goal  the cylinder set down on the shelf, the gripper still closed on it

Only torch and numpy: usable and testable without the simulator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .sgs import SgsConfig, SuccessGuidedSampler

FAMILIES = ("start", "reaching", "grasp", "near_goal")
DEFAULT_FILE = Path(__file__).parent / "t1_bank.npz"


@dataclass
class BankConfig:
    path: str = str(DEFAULT_FILE)
    # The families episodes may start from. The pool is the same whatever is listed here,
    # so "start only" and "all four" differ in nothing else.
    families: tuple[str, ...] = FAMILIES
    # States in the pool, a quarter from each family (the first of each in the file).
    # 0: a quarter of the number of environments, which at 32 steps per iteration and
    # 150-step episodes is about one visit per state per iteration when drawn uniformly.
    size: int = 0
    # Pass over this many states of each family in the file first: states no training
    # pool of up to 4 x skip states has used, for evaluation.
    skip: int = 0
    sampler: str = "sgs"  # or "uniform"
    sgs: SgsConfig = field(default_factory=SgsConfig)


def save(path: str | Path, scene: dict, states: dict[str, dict[str, np.ndarray]]) -> None:
    """``states[family]`` holds ``joints`` (n, 10: arm then fingers), ``object_pose`` (n, 7) and ``closed`` (n,)."""
    missing = [f for f in FAMILIES if f not in states]
    if missing:
        raise ValueError(f"no states for {missing}")
    np.savez_compressed(
        path, scene=json.dumps(scene), families=json.dumps(list(FAMILIES)),
        joints=np.concatenate([states[f]["joints"] for f in FAMILIES]).astype(np.float32),
        object_pose=np.concatenate([states[f]["object_pose"] for f in FAMILIES]).astype(np.float32),
        closed=np.concatenate([states[f]["closed"] for f in FAMILIES]).astype(bool),
        family=np.concatenate([np.full(len(states[f]["joints"]), i, dtype=np.int8) for i, f in enumerate(FAMILIES)]))


class Bank:
    def __init__(self, cfg: BankConfig, num_envs: int, device: str, scene: dict, generator: torch.Generator | None = None):
        if cfg.sampler not in ("sgs", "uniform"):
            raise ValueError(f"sampler is '{cfg.sampler}': it must be 'sgs' or 'uniform'")
        unknown = [f for f in cfg.families if f not in FAMILIES]
        if unknown or not cfg.families:
            raise ValueError(f"families {list(cfg.families)}: choose from {list(FAMILIES)}")
        if not Path(cfg.path).is_file():
            raise FileNotFoundError(f"{cfg.path} not found; write it with: python -m mjlab_gen3_lite.reset_states --bank {cfg.path}")
        with np.load(cfg.path, allow_pickle=False) as f:
            if json.loads(str(f["scene"])) != scene or json.loads(str(f["families"])) != list(FAMILIES):
                raise ValueError(f"{cfg.path} was recorded in a different scene; record it again with mjlab_gen3_lite.reset_states --bank")
            family = f["family"]
            per_family = (cfg.size or max(num_envs // 4, len(FAMILIES))) // len(FAMILIES)
            keep = []
            for i, name in enumerate(FAMILIES):
                rows = np.flatnonzero(family == i)[cfg.skip:]
                if per_family < 1 or len(rows) < per_family:
                    raise ValueError(f"{cfg.path} has {len(rows)} '{name}' states after the first {cfg.skip}; "
                                     f"a pool of {per_family * len(FAMILIES)} needs {per_family}")
                keep.append(rows[:per_family])
            keep = np.concatenate(keep)
            self.joints = torch.as_tensor(f["joints"][keep], dtype=torch.float32, device=device)
            self.object_pose = torch.as_tensor(f["object_pose"][keep], dtype=torch.float32, device=device)
            self.closed = torch.as_tensor(f["closed"][keep], dtype=torch.bool, device=device)
            self.family = torch.as_tensor(family[keep], dtype=torch.long, device=device)
        self.cfg = cfg
        allowed = torch.zeros(len(keep), dtype=torch.bool, device=device)
        for name in cfg.families:
            allowed |= self.family == FAMILIES.index(name)
        self.sampler = SuccessGuidedSampler(len(keep), cfg.sgs, device, uniform=cfg.sampler == "uniform", allowed=allowed, generator=generator)
        # The pool state each environment's current episode started from; -1 before its first reset.
        self.assigned = torch.full((num_envs,), -1, dtype=torch.long, device=device)

    def __len__(self) -> int:
        return len(self.family)

    def finish(self, env_ids: torch.Tensor, success: torch.Tensor, valid: torch.Tensor | None = None) -> None:
        """These environments' episodes have ended with these outcomes. ``valid`` False
        leaves an outcome out: an episode that was not given its full time says nothing
        about the state it started from."""
        state = self.assigned[env_ids]
        counted = state >= 0 if valid is None else (state >= 0) & valid
        self.sampler.record(state[counted], success[counted])

    def draw(self, env_ids: torch.Tensor) -> torch.Tensor:
        """A pool state for each of these environments' next episode."""
        state = self.sampler.sample(len(env_ids))
        self.assigned[env_ids] = state
        return state

    def stats(self) -> dict[str, float]:
        """For the training log: per family, the success rate over the states tried and
        the share of draws it gets now."""
        sampler, n = self.sampler, len(FAMILIES)
        probability, tried = sampler.probabilities(), (sampler.kept > 0).float()
        per_family = torch.stack([torch.bincount(self.family, weights=w, minlength=n)
                                  for w in (sampler.success_rate() * tried, tried, probability)])
        success, share = (per_family[0] / per_family[1].clamp(min=1)).tolist(), per_family[2].tolist()
        out = {}
        for i, name in enumerate(FAMILIES):
            out[f"success_{name}"], out[f"share_{name}"] = success[i], share[i]
        used = sampler.allowed
        out["median_visits"] = float(sampler.visits[used].float().median())
        # 1 / sum(p^2): the number of states the draws are in effect spread over.
        out["effective_states"] = float(1.0 / probability.square().sum())
        out["untried"] = float(1.0 - tried[used].mean())
        return out

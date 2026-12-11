"""Every checkpoint of some training runs, tried from the same starts.

    python -m mjlab_gen3_lite.compare runs/sim2real/gen3_lite_t1_bank_sgs/<run> [more runs] --out curves.json

The runs may have trained from different starts (that is what is being compared), so
their own training logs do not compare. Here each checkpoint gets two sets of episodes
in the calibrated scene, neither of them any run's training pool:

    table     the arm at its reset pose, the cylinder anywhere in the start region: what
              ``evaluate`` measures and what the real arm starts from
    reaching  the open gripper anywhere in the tool box: states of the bank file that no
              training pool of up to 2,048 states has used

Success is the cylinder standing on the shelf, released, when the episode's time is up.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from . import t1
from .bank import DEFAULT_FILE, BankConfig
from .export import checkpoint_loader, contract_policy


def checkpoints(run_dir: str | Path) -> list[tuple[int, Path]]:
    found = [(int(m.group(1)), p) for p in Path(run_dir).glob("model_*.pt") if (m := re.fullmatch(r"model_(\d+)\.pt", p.name))]
    return sorted(found)


def rollout(env: ManagerBasedRlEnv, policy, steps: int) -> float:
    """One episode per environment from a fresh reset: the share that ends in success."""
    env.reset()
    with torch.no_grad():
        for _ in range(steps):
            t1.step_with(env, policy)
    return float(t1.success(env).float().mean())


def compare(run_dirs: list[str], num_envs: int = 256, device: str = "cuda:0", seed: int = 1, every: int = 1,
            bank_file: str = str(DEFAULT_FILE), held_out: int = 512) -> dict[str, list[dict]]:
    steps = round(t1.T1Options().episode_s / t1.CONTROL_PERIOD)
    longer = steps * t1.CONTROL_PERIOD + 1.0  # no episode ends, and so none restarts, inside the count
    starts = {
        "table": t1.T1Options(num_envs=num_envs, episode_s=longer),
        "reaching": t1.T1Options(num_envs=num_envs, episode_s=longer, bank=BankConfig(
            path=bank_file, families=("reaching",), sampler="uniform", skip=held_out, size=4 * held_out)),
    }
    envs = {}
    for name, options in starts.items():
        cfg = t1.t1_env_cfg(options)
        cfg.seed = seed
        envs[name] = ManagerBasedRlEnv(cfg, device=device)
    env_cfg, loader_env, runner = checkpoint_loader(device)
    out: dict[str, list[dict]] = {}
    try:
        for run_dir in run_dirs:
            rows = []
            for iteration, path in checkpoints(run_dir)[::every]:
                runner.load(str(path))
                policy = contract_policy(runner, env_cfg).to(device)
                row = {"iteration": iteration, **{name: round(rollout(env, policy, steps), 4) for name, env in envs.items()}}
                rows.append(row)
                print(f"{run_dir}  iteration {iteration:5d}  table {row['table']:.3f}  reaching {row['reaching']:.3f}", flush=True)
            out[str(run_dir)] = rows
    finally:
        for env in (*envs.values(), loader_env):
            env.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run directories holding model_<iteration>.pt")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--every", type=int, default=1, help="take every n-th checkpoint")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    result = compare(args.runs, args.num_envs, args.device, every=args.every)
    if args.out:
        Path(args.out).write_text(json.dumps({"episodes_per_point": args.num_envs, "runs": result}, indent=2))


if __name__ == "__main__":
    main()

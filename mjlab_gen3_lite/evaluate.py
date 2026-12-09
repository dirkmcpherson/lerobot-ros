"""Evaluate an exported policy in the T1 scene: the artifact the robot side runs
(``policy.pt`` + ``contract.json``), fed the contract's inputs, with deterministic actions.

    python -m mjlab_gen3_lite.evaluate --policy-dir exports/teacher_t1 --num-envs 512 [--dump rollouts.npz]

``--dump`` writes the joint commands for ``sim2real_gen3_lite.guard_replay`` (gate G2:
would the real guard have blocked what this policy does?).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from sim2real_gen3_lite.contract import Contract, command_path_dict

from . import t1


def evaluate(policy_dir: str, num_envs: int = 512, device: str = "cuda:0", seed: int = 1, dump: str = "", **options) -> dict:
    contract = Contract.load(Path(policy_dir) / "contract.json")
    policy = torch.jit.load(str(Path(policy_dir) / contract.policy_file), map_location=device).eval()
    cfg = t1.t1_env_cfg(t1.T1Options(num_envs=num_envs, episode_s=contract.episode_s + 1.0, **options))
    cfg.seed = seed
    # The scene must be the one the contract describes.
    here = command_path_dict(cfg.actions["ee_delta"].command)
    if here != contract.command_path:
        raise RuntimeError("the T1 scene's command path differs from the policy's contract")
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    steps = int(round(contract.episode_s / contract.control_period_s))
    term = t1.action_term(env)
    ever = torch.zeros(num_envs, dtype=torch.bool, device=device)
    first = torch.full((num_envs,), -1, device=device)
    lifted = torch.zeros_like(ever)
    counts = {k: 0 for k in ("ik_rejected", "joint_capped", "guard_blocked", "box_clipped", "lead_clipped", "gripper_toggled")}
    log = {k: [] for k in ("joint_command", "measured_joints", "gripper_command", "measured_gripper", "action")}
    start = t1.object_position(env).clone()
    with torch.no_grad():
        for step in range(steps):
            measured, measured_gripper = term.arm_joints().clone(), term.gripper_position().clone()
            out = policy({"state": t1.obs_state(env), "privileged": t1.obs_privileged(env)})
            action = torch.cat([out[:, :3], out[:, 3:4] - 1.0], dim=-1)  # gripper code 0/1/2 -> -1/0/+1
            env.step(action)
            ok = t1.success(env)
            first = torch.where(ok & ~ever, torch.full_like(first, step), first)
            ever |= ok
            lifted |= t1.lifted(env) > 0.5
            last = term.last
            for k, v in (("ik_rejected", last.ik_rejected), ("joint_capped", last.joint_capped), ("guard_blocked", last.guard_blocked),
                         ("box_clipped", last.limit.box_clipped), ("lead_clipped", last.limit.lead_clipped),
                         ("gripper_toggled", last.gripper_toggled)):
                counts[k] += int(v.sum())
            if dump:
                for k, v in (("joint_command", last.joint_command), ("measured_joints", measured),
                             ("gripper_command", term.gripper_command), ("measured_gripper", measured_gripper), ("action", out)):
                    log[k].append(v.cpu().numpy().copy())
    final = t1.success(env)
    n = num_envs
    k = int(final.sum())
    z = 1.96  # Wilson interval: sensible at 0 and at n successes too
    centre, half = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    result = {
        "policy_dir": str(policy_dir), "contract_hash": contract.content_hash()[:12], "notes": contract.notes, "episodes": n,
        "success_at_end": k / n, "success_at_end_95ci": [round(max(centre - half, 0.0), 3), round(min(centre + half, 1.0), 3)],
        "success_ever": float(ever.float().mean()), "lifted_ever": float(lifted.float().mean()),
        "median_steps_to_success": float(first[first >= 0].float().median()) if bool((first >= 0).any()) else None,
        "per_command": {key: round(v / (steps * n), 4) for key, v in counts.items()},
        "failed_starts": [[round(v, 3) for v in row] for row in start[~final][:10, :2].tolist()],
    }
    if dump:
        np.savez_compressed(dump, object_start=start.cpu().numpy(), first_success_step=first.cpu().numpy(),
                            contract_hash=contract.content_hash(), **{key: np.stack(v) for key, v in log.items()})
    env.close()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy-dir", required=True)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()
    print(json.dumps(evaluate(args.policy_dir, args.num_envs, args.device, args.seed, args.dump), indent=2))


if __name__ == "__main__":
    main()

"""Gate G1b: can a scripted top-down grasp do T1 in this scene, through the command path?

    python -m mjlab_gen3_lite.check_scripted_grasp --num-envs 256 --physics-dt 0.0025
"""

import argparse
import json

import torch
from mjlab.envs import ManagerBasedRlEnv

from . import t1
from .scripted import ScriptedPickPlace


def run(num_envs: int, physics_dt: float, steps: int, device: str, seed: int = 0, dump: str = "", **options) -> dict:
    cfg = t1.t1_env_cfg(t1.T1Options(num_envs=num_envs, physics_dt=physics_dt, episode_s=steps * t1.CONTROL_PERIOD + 1.0, **options))
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    policy = ScriptedPickPlace(env)
    start = t1.object_position(env).clone()
    ever, lifted_ever, first = (torch.zeros(num_envs, dtype=torch.bool, device=device) for _ in range(2)), None, None
    succeeded, lifted_ever = ever
    first = torch.full((num_envs,), -1, device=device)
    counts = {k: 0 for k in ("ik_rejected", "joint_capped", "guard_blocked", "box_clipped", "lead_clipped")}
    log = {k: [] for k in ("joint_command", "measured_joints", "gripper_command", "measured_gripper")}
    for step in range(steps):
        term = t1.action_term(env)
        measured, measured_gripper = term.arm_joints().clone(), term.gripper_position().clone()
        env.step(policy())
        if dump:
            for k, v in (("joint_command", term.last.joint_command), ("measured_joints", measured),
                         ("gripper_command", term.gripper_command), ("measured_gripper", measured_gripper)):
                log[k].append(v.cpu().numpy().copy())
        ok = t1.success(env)
        first = torch.where(ok & ~succeeded, torch.full_like(first, step), first)
        succeeded |= ok
        lifted_ever |= t1.lifted(env) > 0.5
        out = t1.action_term(env).last
        for k, v in (("ik_rejected", out.ik_rejected), ("joint_capped", out.joint_capped), ("guard_blocked", out.guard_blocked),
                     ("box_clipped", out.limit.box_clipped), ("lead_clipped", out.limit.lead_clipped)):
            counts[k] += int(v.sum())
    final = t1.success(env)
    result = {
        "num_envs": num_envs, "physics_dt": physics_dt, "steps": steps,
        "success_at_end": float(final.float().mean()), "success_ever": float(succeeded.float().mean()),
        "lifted_ever": float(lifted_ever.float().mean()), "upright_at_end": float((t1.object_upright(env) > 0.95).float().mean()),
        "median_steps_to_success": float(first[first >= 0].float().median()) if bool((first >= 0).any()) else None,
        "per_command": {k: round(v / (steps * num_envs), 4) for k, v in counts.items()},
        "failed_starts": [[round(v, 3) for v in row] for row in start[~final][:10, :2].tolist()],
    }
    if dump:
        import numpy as np

        np.savez_compressed(dump, **{k: np.stack(v) for k, v in log.items()})
    env.close()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--physics-dt", type=float, default=0.0025)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--object-shape", default="prism")
    ap.add_argument("--dump", default="", help="write the joint commands to this .npz, for sim2real_gen3_lite.guard_replay")
    args = ap.parse_args()
    print(json.dumps(run(args.num_envs, args.physics_dt, args.steps, args.device, dump=args.dump, object_shape=args.object_shape), indent=2))


if __name__ == "__main__":
    main()

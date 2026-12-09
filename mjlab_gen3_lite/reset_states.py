"""Record states in which the gripper holds the cylinder, for training resets.

    python -m mjlab_gen3_lite.reset_states --out mjlab_gen3_lite/t1_reset_states.npz

Why: a teacher trained only from "cylinder on the table" learned to carry the cylinder to
the shelf and then never let go. By the time it arrived there its gripper output sat
far on the "close" side and its exploration noise had shrunk, so "open" was a 4.8-sigma
sample that never happened (8 Dec 2026, runs 1 and 2). Starting a share of the episodes
already holding the cylinder, half of them set down on the shelf, puts the release in
front of the policy from the first iteration, while it still explores.

The states come from the scripted pick-and-place (``scripted.py``) run in the T1 scene:
every control step in which the gripper holds the cylinder off the table is a candidate.
The file records the scene it was made in and ``t1.load_reset_states`` refuses it in
another one.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from . import assets, t1
from .scripted import ScriptedPickPlace


def collect(num_envs: int = 256, steps: int = 135, device: str = "cuda:0", seed: int = 0, per_kind: int = 2000) -> dict[str, np.ndarray]:
    cfg = t1.t1_env_cfg(t1.T1Options(num_envs=num_envs, episode_s=steps * t1.CONTROL_PERIOD + 1.0))
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    # Set the cylinder down anywhere the shelf counts as "on", and keep hold of it there for a while.
    reach = torch.tensor([assets.SHELF_SIZE[0] / 2 - 0.025, assets.SHELF_SIZE[1] / 2 - 0.025], device=device)
    offset = (2 * torch.rand(num_envs, 2, device=device) - 1) * reach
    policy = ScriptedPickPlace(env, release_dwell=20, place_offset=offset)
    term = t1.action_term(env)
    robot, obj = env.scene["robot"], env.scene["object"]
    ids = torch.tensor(robot.find_joints((*assets.ARM_JOINTS, *assets.FINGER_JOINTS), preserve_order=True)[0], device=device)
    close = term.cfg.command.gripper_close_position
    joints, poses, shelf = [], [], []
    for _ in range(steps):
        env.step(policy())
        # Held: the gripper is commanded closed, has stalled on the cylinder, and the
        # cylinder is between the fingers and off the table.
        grip = term.gripper_position()
        position = t1.object_position(env)
        between = (t1.finger_center(env) - position).norm(dim=-1) < 0.035
        held = (term.gripper_command >= close - 1e-6) & (grip > 0.15) & (grip < 0.80) & between & (position[:, 2] > assets.OBJECT_HEIGHT / 2 + 0.01)
        held &= t1.object_upright(env) > 0.95
        if held.any():
            joints.append(robot.data.joint_pos[held][:, ids].cpu().numpy())
            poses.append(torch.cat([obj.data.root_link_pos_w[held] - env.scene.env_origins[held], obj.data.root_link_quat_w[held]], dim=-1).cpu().numpy())
            shelf.append(t1.on_shelf(env)[held].cpu().numpy())
    env.close()
    joints, poses, shelf = np.concatenate(joints), np.concatenate(poses), np.concatenate(shelf)
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.flatnonzero(flag))[:per_kind] for flag in (shelf, ~shelf)])
    return {"joints": joints[keep].astype(np.float32), "object_pose": poses[keep].astype(np.float32), "on_shelf": shelf[keep]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(t1.RESET_STATES_FILE))
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    states = collect(args.num_envs, device=args.device)
    np.savez_compressed(args.out, scene=json.dumps(t1.reset_scene_signature()), **states)
    n = int(states["on_shelf"].sum())
    print(f"Wrote {args.out}: {n} states held on the shelf, {len(states['on_shelf']) - n} held in the air.")


if __name__ == "__main__":
    main()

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

The reset bank (``bank.py``: a fixed pool for uniform or success-guided draws) is
written here too, with two more families, and can be probed with a random policy:

    python -m mjlab_gen3_lite.reset_states --bank mjlab_gen3_lite/t1_bank.npz
    python -m mjlab_gen3_lite.reset_states --probe mjlab_gen3_lite/t1_bank.npz
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import sample_uniform
from scipy.stats import qmc

from sim2real_gen3_lite import t1_task

from . import assets, bank, t1
from .scripted import ScriptedPickPlace


def collect(num_envs: int = 256, steps: int = 135, device: str = "cuda:0", seed: int = 0, per_kind: int = 2000) -> dict[str, np.ndarray]:
    cfg = t1.t1_env_cfg(t1.T1Options(num_envs=num_envs, episode_s=steps * t1.CONTROL_PERIOD + 1.0))
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    # Set the cylinder down anywhere the shelf counts as "on", and keep hold of it there for a while.
    reach = torch.tensor([assets.SHELF_SIZE[0] / 2 - 0.025, assets.SHELF_SIZE[1] / 2 - 0.025], device=device)
    offset = sample_uniform(-reach, reach, (num_envs, 2), device)
    policy = ScriptedPickPlace(env, release_dwell=20, place_offset=offset)
    term = t1.action_term(env)
    robot, obj, ids = env.scene["robot"], env.scene["object"], t1.state_joint_ids(env)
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


def start_states(count: int, seed: int = 0) -> dict[str, np.ndarray]:
    """The arm at its reset pose and the cylinder standing in the start region. The
    positions are a Sobol sequence, whose first n points cover the region evenly for
    any n that is a power of two (a pool takes the first of each family)."""
    corners = np.array([t1_task.START_X, t1_task.START_Y]).T  # the low corner, then the high one
    pose = np.zeros((count, 7), dtype=np.float32)
    pose[:, :2] = qmc.scale(qmc.Sobol(d=2, scramble=True, seed=seed).random(count), *corners)
    pose[:, 2], pose[:, 3] = assets.OBJECT_HEIGHT / 2 + 0.001, 1.0
    joints = np.tile(np.array([*t1.TOP_DOWN, *assets.driver_to_model_gripper(0.0)], dtype=np.float32), (count, 1))
    return {"joints": joints, "object_pose": pose, "closed": np.zeros(count, dtype=bool)}


def collect_reaching(count: int, num_envs: int = 1024, device: str = "cuda:0", seed: int = 0, across: int = 45, down: int = 45,
                     settle: int = 12, max_rounds: int = 12) -> dict[str, np.ndarray]:
    """The open gripper somewhere in the tool box, the cylinder standing in the start
    region, untouched. Each state is reached through the command path from the reset
    pose (across at the reset height, then straight down), so it is one the arm's limits
    allow. Kept: the tool arrived and is still, and the cylinder has not moved."""
    cfg = t1.t1_env_cfg(t1.T1Options(num_envs=num_envs, episode_s=(across + down + settle) * t1.CONTROL_PERIOD + 2.0))
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=device)
    robot, obj, ids = env.scene["robot"], env.scene["object"], t1.state_joint_ids(env)
    lo, hi = (torch.tensor(corner, device=device) for corner in t1_task.TOOL_BOX)
    joints, poses, tried = [], [], 0
    for _ in range(max_rounds):
        env.reset()
        cylinder = t1.object_position(env).clone()
        target = sample_uniform(lo, hi, (num_envs, 3), device)
        height = t1.tool_position(env)[:, 2].clone()
        for step in range(across + down + settle):
            tool, goal = t1.tool_position(env), target.clone()
            if step < across:
                goal[:, 2] = height
            move = ((goal - tool) / 0.02).clamp(-1.0, 1.0) * (step < across + down)  # half the error per step, at most 1 cm
            env.step(torch.cat([move, torch.ones(num_envs, 1, device=device)], dim=-1))  # +1: open
        arrived = (t1.tool_position(env) - target).norm(dim=-1) < 0.004
        still = robot.data.joint_vel[:, ids].abs().amax(dim=-1) < 0.02
        untouched = ((t1.object_position(env) - cylinder).norm(dim=-1) < 0.002) & (t1.object_upright(env) > 0.995)
        valid = arrived & still & untouched & (t1.action_term(env).gripper_position() < 0.1)
        tried += num_envs
        joints.append(robot.data.joint_pos[valid][:, ids].cpu().numpy())
        poses.append(torch.cat([obj.data.root_link_pos_w[valid] - env.scene.env_origins[valid], obj.data.root_link_quat_w[valid]], dim=-1).cpu().numpy())
        if sum(len(j) for j in joints) >= count:
            break
    env.close()
    joints, poses = np.concatenate(joints), np.concatenate(poses)
    if len(joints) < count:
        raise RuntimeError(f"only {len(joints)} of {tried} reaching targets gave a valid state; {count} wanted")
    print(f"reaching: {len(joints)} of {tried} targets gave a valid state")
    return {"joints": joints[:count].astype(np.float32), "object_pose": poses[:count].astype(np.float32), "closed": np.zeros(count, dtype=bool)}


def stays_put(states: dict[str, np.ndarray], device: str = "cuda:0", steps: int = 20, tolerance: float = 0.002) -> np.ndarray:
    """Which of these states stay as they are when an episode starts from them and
    nothing is commanded for ``steps`` control steps: the tool and the cylinder each
    within ``tolerance`` of where they were loaded, the cylinder upright. (OmniReset
    keeps a recorded reset state only if it passes this kind of check.) A state in which
    the arm leans on something does not: loaded, it is held at its measured joints and
    the contact pushes it away."""
    n = len(states["joints"])
    env = ManagerBasedRlEnv(t1.t1_env_cfg(t1.T1Options(num_envs=n, episode_s=steps * t1.CONTROL_PERIOD + 2.0)), device=device)
    env.reset()
    everyone = torch.arange(n, device=device)
    t1.write_joints(env, everyone, torch.as_tensor(states["joints"], dtype=torch.float32, device=device))
    t1.write_object(env, everyone, torch.as_tensor(states["object_pose"], dtype=torch.float32, device=device))
    t1.action_term(env).start_closed(everyone[torch.as_tensor(states["closed"], device=device)])
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    tool, cylinder = t1.tool_position(env).clone(), t1.object_position(env).clone()
    for _ in range(steps):
        env.step(torch.zeros(n, 4, device=device))
    kept = ((t1.tool_position(env) - tool).norm(dim=-1) < tolerance) & ((t1.object_position(env) - cylinder).norm(dim=-1) < tolerance)
    kept &= t1.object_upright(env) > 0.995
    env.close()
    return kept.cpu().numpy()


def collect_bank(per_family: int = 1024, num_envs: int = 256, device: str = "cuda:0", seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    spare = max(per_family // 8, 8)  # recorded beyond what is wanted, for those that do not stay put
    held = collect(num_envs, device=device, seed=seed, per_kind=per_family + spare)
    families = {"start": start_states(per_family, seed), "reaching": collect_reaching(per_family + spare, device=device, seed=seed)}
    for name, flag in (("grasp", ~held["on_shelf"]), ("near_goal", held["on_shelf"])):
        families[name] = {"joints": held["joints"][flag], "object_pose": held["object_pose"][flag], "closed": np.ones(int(flag.sum()), dtype=bool)}
    sizes = [len(states["joints"]) for states in families.values()]
    kept = np.split(stays_put({k: np.concatenate([states[k] for states in families.values()]) for k in ("joints", "object_pose", "closed")}, device),
                    np.cumsum(sizes)[:-1])
    for (name, states), keep in zip(families.items(), kept, strict=True):
        print(f"{name}: {int(keep.sum())} of {len(keep)} recorded states stay put")
        if keep.sum() < per_family:
            raise RuntimeError(f"only {int(keep.sum())} '{name}' states stay put when loaded; {per_family} wanted")
        families[name] = {k: v[keep][:per_family] for k, v in states.items()}
    return families


def probe(path: str, num_envs: int = 1024, device: str = "cuda:0", seed: int = 0, policy=None, size: int = 0,
          families: tuple[str, ...] = bank.FAMILIES, scripted: bool = False, details: dict | None = None) -> dict[str, dict[str, float]]:
    """One episode from each state the pool gives ``num_envs`` environments, under
    ``policy`` (a contract policy), the scripted pick and place (``scripted``: it expects
    an open gripper, so only for "start" and "reaching"), or, with neither, motion and
    gripper commands drawn at random. Per family: the share of episodes that end in
    success (what the sampler is told), and the share in which success held at some step."""
    options = t1.T1Options(num_envs=num_envs, bank=bank.BankConfig(path=path, sampler="uniform", size=size, families=tuple(families)))
    cfg = t1.t1_env_cfg(options)
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    pool = t1.bank_of(env, options.bank)
    family = pool.family[pool.assigned].clone()  # of each environment's first episode
    first = torch.ones(num_envs, dtype=torch.bool, device=device)
    ever = torch.zeros(num_envs, dtype=torch.bool, device=device)
    script = ScriptedPickPlace(env) if scripted else None
    with torch.no_grad():
        for _ in range(round(options.episode_s / t1.CONTROL_PERIOD)):
            if script is not None:
                env.step(script())
            elif policy is None:
                env.step(torch.cat([sample_uniform(-1.0, 1.0, (num_envs, 3), device), torch.randint(-1, 2, (num_envs, 1), device=device).float()], dim=-1))
            else:
                t1.step_with(env, policy)
            first &= env.episode_length_buf > 0  # zero: that environment has just been reset
            ever |= first & t1.success(env)
    sampler = pool.sampler
    successes, kept = sampler.success_rate() * sampler.kept, sampler.kept
    env.close()
    if details is not None:  # per pool state, for a closer look
        details.update(joints=pool.joints.cpu().numpy(), object_pose=pool.object_pose.cpu().numpy(), family=pool.family.cpu().numpy(),
                       successes=successes.cpu().numpy(), episodes=kept.cpu().numpy())
    out = {}
    for i, name in enumerate(bank.FAMILIES):
        if name not in families:
            continue
        member = pool.family == i
        out[name] = {"episodes": int(kept[member].sum()),
                     "success_at_end": round(float(successes[member].sum() / kept[member].sum().clamp(min=1)), 4),
                     "success_at_some_step": round(float(ever[family == i].float().mean()), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(t1.RESET_STATES_FILE))
    ap.add_argument("--bank", default="", help="write the reset bank (four families) to this file instead")
    ap.add_argument("--per-family", type=int, default=1024)
    ap.add_argument("--probe", default="", help="try a random policy from the states of this bank file")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.probe:
        print(json.dumps(probe(args.probe, device=args.device), indent=2))
        return
    if args.bank:
        families = collect_bank(args.per_family, args.num_envs, args.device)
        bank.save(args.bank, t1.reset_scene_signature(), families)
        print(f"Wrote {args.bank}: {args.per_family} states in each of {list(families)}.")
        return
    states = collect(args.num_envs, device=args.device)
    np.savez_compressed(args.out, scene=json.dumps(t1.reset_scene_signature()), **states)
    n = int(states["on_shelf"].sum())
    print(f"Wrote {args.out}: {n} states held on the shelf, {len(states['on_shelf']) - n} held in the air.")


if __name__ == "__main__":
    main()

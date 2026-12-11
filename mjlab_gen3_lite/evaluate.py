"""Evaluate an exported policy in the T1 scene: the artifact the robot side runs
(``policy.pt`` + ``contract.json``), fed the contract's inputs, with deterministic actions.

    python -m mjlab_gen3_lite.evaluate --policy-dir exports/teacher_t1 --num-envs 512 [--dump rollouts.npz]

``--dump`` writes the joint commands for ``sim2real_gen3_lite.guard_replay`` (gate G2:
would the real guard have blocked what this policy does?).

``--conditions training`` evaluates under the training randomization instead of the
calibrated scene as it is.

``--privileged known_start`` rehearses the real arm's first run (plan, arm R0). There the
teacher is not given the object's position: the object stands on a mark, and the robot
side's ``KnownStartObject`` takes it to stay there until the gripper stalls on it and
to move with the tool from then. Here the same class feeds the teacher, with the object
standing up to ``--placement-error-mm`` from its mark in x and y.

``--marks 0 3 16 19 9`` starts the object on those marks of the contract's evaluation
grid (in turn across the environments) and not anywhere in the start region: the starts
the arm run uses (``runner.marks`` in ``config/sim2real/t1_real_teacher.json``), and what
``export_replay`` needs for sequences that are replayed on the arm with the object there.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from scipy.stats import binomtest

from sim2real_gen3_lite.contract import Contract, command_path_dict
from sim2real_gen3_lite.known_start import KnownStartObject

from . import assets, t1


def place_on_marks(env: ManagerBasedRlEnv, grid: list[list[float]], marks: list[int]) -> torch.Tensor:
    """Move each environment's object to a grid mark (in turn), keeping its height and
    turn. Returns the mark index per environment."""
    if any(m < 0 or m >= len(grid) for m in marks):
        raise ValueError(f"marks {marks}: the contract's evaluation grid has {len(grid)} marks")
    which = torch.tensor(marks, device=env.device)[torch.arange(env.num_envs, device=env.device) % len(marks)]
    obj = env.scene["object"]
    pose = torch.cat([obj.data.root_link_pos_w, obj.data.root_link_quat_w], dim=-1).clone()
    pose[:, :2] = torch.tensor(grid, dtype=pose.dtype, device=env.device)[which, :2]
    obj.write_root_link_pose_to_sim(pose)
    obj.write_root_link_velocity_to_sim(torch.zeros(env.num_envs, 6, device=env.device))
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    return which


def measure_held_offset(policy, num_envs: int = 64, device: str = "cuda:0", policy_device: str | None = None, seed: int = 1) -> dict | None:
    """Where the cylinder sits relative to the tool point while this policy carries it:
    the median over one episode per environment in the calibrated scene, the policy told
    the truth. The robot side's ``KnownStartObject`` uses it (through the contract) for
    the object's position once the gripper has stalled on it. None when the policy
    carries the cylinder in fewer than a quarter of the environments."""
    cfg = t1.t1_env_cfg(t1.T1Options(num_envs=num_envs, episode_s=16.0))
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    term, close = t1.action_term(env), None
    close = term.cfg.command.gripper_close_position
    samples = []
    with torch.no_grad():
        for _ in range(120):
            t1.step_with(env, policy, policy_device=policy_device)
            carried = (t1.lifted(env) > 0.5) & (term.gripper_command == close) & ~t1.on_shelf(env)
            relative = t1.object_position(env) - t1.tool_position(env)
            samples.append(torch.where(carried[:, None], relative, torch.full_like(relative, float("nan"))))
    env.close()
    per_env = torch.stack(samples).nanmedian(dim=0).values  # (envs, 3); nan where it was never carried
    per_env = per_env[~per_env.isnan().any(dim=1)].cpu().numpy()
    if len(per_env) < num_envs / 4:
        return None
    return {"offset": [round(float(v), 4) for v in np.median(per_env, axis=0)],
            "spread_m": [round(float(v), 4) for v in np.percentile(per_env, 95, axis=0) - np.percentile(per_env, 5, axis=0)],
            "environments": int(len(per_env))}


def evaluate(policy_dir: str, num_envs: int = 512, device: str = "cuda:0", seed: int = 1, dump: str = "",
             privileged: str = "state", placement_error_m: float = 0.0, marks: list[int] | None = None, **options) -> dict:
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
    on_mark = place_on_marks(env, contract.evaluation_grid, marks) if marks else None
    steps = int(round(contract.episode_s / contract.control_period_s))
    term = t1.action_term(env)
    ever = torch.zeros(num_envs, dtype=torch.bool, device=device)
    first = torch.full((num_envs,), -1, device=device)
    lifted = torch.zeros_like(ever)
    counts = {k: 0 for k in ("ik_rejected", "joint_capped", "guard_blocked", "box_clipped", "lead_clipped", "gripper_toggled")}
    working, working_steps = dict.fromkeys(counts, 0), 0  # the same, over the commands sent before the first success
    log = {k: [] for k in ("joint_command", "measured_joints", "gripper_command", "measured_gripper", "action")}
    start = t1.object_position(env).clone()
    trackers = None
    if privileged == "known_start":
        cmd = term.cfg.command
        rng = np.random.default_rng(seed)
        told_start = start.cpu().numpy().astype(float)  # where the tracker is told the object stands
        told_start[:, :2] += rng.uniform(-placement_error_m, placement_error_m, (num_envs, 2))
        told_start[:, 2] = assets.OBJECT_HEIGHT / 2  # the contract's evaluation grid gives the centre height
        held = contract.start_region.get("held_offset")
        trackers = [KnownStartObject(m, cmd.gripper_open_position, cmd.gripper_close_position, held_offset=held) for m in told_start]
    elif privileged != "state":
        raise ValueError("privileged is 'state' or 'known_start'")
    with torch.no_grad():
        for step in range(steps):
            measured, measured_gripper = term.arm_joints().clone(), term.gripper_position().clone()
            told = t1.obs_privileged(env)
            if trackers is not None:
                tool = t1.tool_position(env)
                rows = zip(tool.cpu().numpy(), measured_gripper.cpu().numpy(), term.gripper_code.cpu().numpy(), strict=True)
                where = np.stack([tr.update(*row) for tr, row in zip(trackers, rows, strict=True)])
                told = torch.cat([torch.as_tensor(where, dtype=tool.dtype, device=device) - tool, t1.shelf_top_center(env)], dim=-1)
            out = t1.step_with(env, policy, told)
            before = ~ever
            working_steps += int(before.sum())
            ok = t1.success(env)
            first = torch.where(ok & ~ever, torch.full_like(first, step), first)
            ever |= ok
            lifted |= t1.lifted(env) > 0.5
            last = term.last
            for k, v in (("ik_rejected", last.ik_rejected), ("joint_capped", last.joint_capped), ("guard_blocked", last.guard_blocked),
                         ("box_clipped", last.limit.box_clipped), ("lead_clipped", last.limit.lead_clipped),
                         ("gripper_toggled", last.gripper_toggled)):
                counts[k] += int(v.sum())
                working[k] += int((v & before).sum())
            if dump:
                for k, v in (("joint_command", last.joint_command), ("measured_joints", measured),
                             ("gripper_command", term.gripper_command), ("measured_gripper", measured_gripper), ("action", out)):
                    log[k].append(v.cpu().numpy().copy())
    final = t1.success(env)
    n = num_envs
    k = int(final.sum())
    interval = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")  # sensible at 0 and at n successes too
    result = {
        "policy_dir": str(policy_dir), "contract_hash": contract.content_hash()[:12], "notes": contract.notes, "episodes": n,
        "privileged": privileged, "placement_error_m": placement_error_m,
        "marks": {int(m): f"{int((final & (on_mark == m)).sum())}/{int((on_mark == m).sum())}" for m in marks} if marks else None,
        "success_at_end": k / n, "success_at_end_95ci": [round(interval.low, 3), round(interval.high, 3)],
        "success_ever": float(ever.float().mean()), "lifted_ever": float(lifted.float().mean()),
        "median_steps_to_success": float(first[first >= 0].float().median()) if bool((first >= 0).any()) else None,
        "per_command": {key: round(v / (steps * n), 4) for key, v in counts.items()},
        # Up to the first success only: afterwards a teacher may sit against the tool box until the episode ends.
        "per_command_before_success": {key: round(v / max(working_steps, 1), 4) for key, v in working.items()},
        "failed_starts": [[round(v, 3) for v in row] for row in start[~final][:10, :2].tolist()],
    }
    if dump:
        np.savez_compressed(dump, object_start=start.cpu().numpy(), first_success_step=first.cpu().numpy(),
                            mark=(on_mark.cpu().numpy() if marks else np.full(num_envs, -1)),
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
    ap.add_argument("--conditions", default="calibrated", choices=("calibrated", "training"))
    ap.add_argument("--privileged", default="state", choices=("state", "known_start"))
    ap.add_argument("--placement-error-mm", type=float, default=0.0)
    ap.add_argument("--marks", type=int, nargs="*", default=None, help="start the object on these marks of the contract's grid")
    args = ap.parse_args()
    options = {}
    if args.conditions == "training":
        from dataclasses import asdict

        from .tasks import training_options

        skip = ("num_envs", "episode_s", "reset_state_fraction", "reset_states")  # an evaluation starts with the object on the table
        options = {k: v for k, v in asdict(training_options()).items() if k not in skip}
    print(json.dumps(evaluate(args.policy_dir, args.num_envs, args.device, args.seed, args.dump, privileged=args.privileged,
                              placement_error_m=args.placement_error_mm / 1000.0, marks=args.marks, **options), indent=2))


if __name__ == "__main__":
    main()

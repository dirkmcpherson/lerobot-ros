"""Replay simulated joint commands through the real workspace guard (plan, gate G2).

The training simulator checks commands with a sphere proxy (``control_model.GuardProxy``);
the arm checks them with ``WorkspaceGuard`` (mesh distances to the table plane, the
no-go boxes, the guard box, and the arm itself). A policy trained against the proxy may
learn motions the real guard would stop. This runs the commands a simulated policy sent
through the real guard, with the adapter's rule (a command is blocked when it violates
and is no better than where the arm is), and reports how many would have been blocked.

    python -m sim2real_gen3_lite.guard_replay rollouts.npz --kortex ~/workspace/ros2_kortex_ws/src/ros2_kortex \
        --robot-config config/sim2real/t1_real_teacher.json

``--robot-config`` builds the guard from that configuration's robot block (its table
plane, guard box and no-go boxes), which is the guard the policy will meet. Without it
the guard has ``Gen3LiteHilConfig``'s defaults and no no-go boxes.

``rollouts.npz`` holds ``joint_command`` (T, B, 6), ``measured_joints`` (T, B, 6),
``gripper_command`` (T, B) and ``measured_gripper`` (T, B), as written by
``python -m mjlab_gen3_lite.check_scripted_grasp --dump``. Needs the kortex meshes (the
ros2_kortex checkout or a ROS installation) and hpp-fcl, not ROS itself.
"""

import argparse
import json
from pathlib import Path

import numpy as np

GATE_BLOCKED_FRACTION = 0.01


def make_guard(urdf_path: str, kortex_src: str | None, cfg=None):
    from lerobot_backends.ros2.workspace_guard import WorkspaceGuard
    from lerobot_robot_ros import Gen3LiteHilConfig

    cfg = cfg or Gen3LiteHilConfig()
    iface = cfg.ros2_interface
    srdf = None
    if kortex_src:
        cand = Path(kortex_src) / "kortex_moveit_config/kinova_gen3_lite_moveit_config/config/gen3_lite.srdf"
        srdf = str(cand) if cand.is_file() else None
    return WorkspaceGuard(
        urdf_path=urdf_path, arm_joint_names=iface.arm_joint_names, gripper_joint_name=iface.gripper_joint_name,
        plane_z=cfg.plane_z, plane_margin=cfg.plane_margin, self_margin=cfg.self_collision_margin,
        box_min=cfg.workspace_min, box_max=cfg.workspace_max, srdf_path=srdf,
        package_dirs=[str(kortex_src)] if kortex_src else cfg.mesh_package_dirs,
        no_go_boxes=[{"name": b.name, "min": b.min, "max": b.max} for b in cfg.no_go_boxes], no_go_margin=cfg.no_go_margin,
    )


def robot_config(path: str | Path):
    """The robot configuration in a ``config/sim2real`` file."""
    import draccus

    import lerobot_robot_ros  # noqa: F401  (registers the robot types)
    from lerobot.robots import RobotConfig

    return draccus.decode(RobotConfig, json.loads(Path(path).read_text())["robot"])  # nested fields (no-go boxes) included


def replay(guard, joint_command, measured_joints, gripper_command, measured_gripper, max_envs: int | None = None) -> dict:
    """Fraction of commands the real guard would have blocked, and why."""
    t, b, _ = joint_command.shape
    b = min(b, max_envs or b)
    blocked, reasons, worst = 0, {}, 0.0
    per_env = np.zeros(b, int)
    for e in range(b):
        for k in range(t):
            violation, reason = guard.assess(joint_command[k, e], float(gripper_command[k, e]))
            if violation <= 0:
                continue
            current, _ = guard.assess(measured_joints[k, e], float(measured_gripper[k, e]))
            if violation >= current - 1e-6:  # Gen3LiteRos._guard_action: not better than where the arm is
                blocked += 1
                per_env[e] += 1
                key = reason.split(":")[0].split(" (")[0][:60]
                reasons[key] = reasons.get(key, 0) + 1
                worst = max(worst, violation)
    total = t * b
    return {"commands": total, "blocked": blocked, "blocked_fraction": blocked / total,
            "episodes_with_a_block": float((per_env > 0).mean()), "worst_violation_m": worst,
            "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]),
            "gate": GATE_BLOCKED_FRACTION, "passes_gate": blocked / total < GATE_BLOCKED_FRACTION}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rollouts")
    ap.add_argument("--kortex", default=None, help="ros2_kortex checkout (holds kortex_description); default: ROS installation")
    ap.add_argument("--urdf", default="tests/fixtures/gen3_lite.urdf")
    ap.add_argument("--max-envs", type=int, default=None)
    ap.add_argument("--robot-config", default=None, help="a config/sim2real/*.json file: use its guard settings and no-go boxes")
    args = ap.parse_args()
    with np.load(args.rollouts) as f:
        data = {k: f[k] for k in f.files}
    cfg = robot_config(args.robot_config) if args.robot_config else None
    result = replay(make_guard(args.urdf, args.kortex, cfg), data["joint_command"], data["measured_joints"],
                    data["gripper_command"], data["measured_gripper"], args.max_envs)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passes_gate"] else 1)


if __name__ == "__main__":
    main()

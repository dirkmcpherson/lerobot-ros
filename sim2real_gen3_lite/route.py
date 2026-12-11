"""Driving the arm to the task's reset pose without the workspace guard stopping it halfway.

``Gen3LiteRos.go_home`` drives a straight line in joint space and raises when the guard
blocks a waypoint, by which time the arm has moved. On 9 Dec 2026 the straight path from
Kinova's home pose to T1's top-down reset pose took the tool 9.6 cm outside the guard's
box, and the first run of the session stopped a few centimetres in.

Here the path is checked against the same guard before anything moves. When the straight
path is blocked, the route through the task's intermediate pose is checked instead; when
that is blocked too, nothing moves and the error says where and why.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class RouteBlocked(RuntimeError):
    """The workspace guard would stop the move; nothing has been commanded."""


def blocked_at(guard, start, goal, gripper: float = 0.0, step_rad: float = 0.005,
               start_gripper: float | None = None) -> tuple[float, str] | None:
    """Where the guard would refuse a command on the straight joint path from ``start``
    to ``goal``: (fraction of the path, the guard's reason), or None when it is clear.

    The rule is the robot class's: a waypoint is refused when it violates the guard and
    is no better than where the arm is, so a path that only leaves a violation is clear.
    ``go_home`` commands every waypoint with the gripper open (``gripper``) and compares
    the first with the arm as it is, gripper as measured (``start_gripper``). Its own
    waypoints are 0.03 rad apart at the default speed; these are finer, so this check
    refuses at least what the move would.
    """
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    n = max(1, int(np.ceil(np.abs(goal - start).max() / step_rad)))
    previous, _ = guard.assess(start, gripper if start_gripper is None else start_gripper)
    for k in range(1, n + 1):
        violation, reason = guard.assess(start + (goal - start) * k / n, gripper)
        if violation > 0 and violation >= previous - 1e-6:
            return k / n, reason
        previous = violation
    return None


def plan(guard, start, reset, via=None, gripper: float = 0.0, start_gripper: float | None = None) -> list[np.ndarray]:
    """The joint targets to drive, in order, from ``start`` to ``reset``: the reset pose
    alone when the straight path is clear, otherwise ``via`` and then the reset pose.
    ``guard`` None (the fake arm, or the guard switched off): nothing to check."""
    reset = np.asarray(reset, float)
    if guard is None:
        return [reset]
    direct = blocked_at(guard, start, reset, gripper, start_gripper=start_gripper)
    if direct is None:
        return [reset]
    if via is None:
        raise RouteBlocked(f"The straight joint path to the reset pose is blocked {direct[0]:.0%} of the way ({direct[1]}), "
                           "and the configuration names no intermediate pose (reset_via). Nothing was commanded.")
    via = np.asarray(via, float)
    for a, b, held, name in ((start, via, start_gripper, "to the intermediate pose"),
                             (via, reset, None, "from the intermediate pose to the reset pose")):
        hit = blocked_at(guard, a, b, gripper, start_gripper=held)
        if hit is not None:
            raise RouteBlocked(f"The straight joint path to the reset pose is blocked {direct[0]:.0%} of the way ({direct[1]}), and "
                               f"so is the path {name}, {hit[0]:.0%} of the way ({hit[1]}). Nothing was commanded. Move the arm "
                               "clear (SpaceMouse, or the Kinova app with the driver stopped) and start again.")
    return [via, reset]


def measured(robot) -> tuple[np.ndarray, float | None]:
    """Arm joints and gripper as the robot reports them now."""
    obs, iface = robot.get_observation(), robot.config.ros2_interface
    gripper = obs.get("gripper.pos")
    return np.array([float(obs[f"{name}.pos"]) for name in iface.arm_joint_names]), None if gripper is None else float(gripper)


def measured_joints(robot) -> np.ndarray:
    return measured(robot)[0]


def require_no_homing_on_connect(robot_cfg) -> None:
    """Refuse a configuration that makes the arm move when it connects.

    ``connect()`` with ``home_on_connect`` drives the straight joint path to Kinova's
    home pose, and no check of that path comes first: the guard blocks it from the
    task's reset pose (and blocked it on the arm on 9 Dec 2026). These entry points go
    to the reset pose themselves, by a checked route. Simulated arms are left alone.
    """
    if getattr(robot_cfg, "home_on_connect", False) and str(getattr(robot_cfg, "type", "")) == "gen3_lite_hil":
        raise RouteBlocked("robot.home_on_connect is true: connecting would drive the arm to the home pose along a path "
                           "nothing has checked. Set it to false (config/sim2real/t1_real_teacher.json and t1_sysid.json do); "
                           "the move to the reset pose is checked against the workspace guard first. Nothing was commanded.")


def go_to_reset(robot, reset, via=None) -> list[np.ndarray]:
    """Check the route from where the arm is, then drive it (``robot.go_home`` per leg:
    slow, guarded, gripper opened). Each leg is checked again from the measured pose
    just before it is driven. Returns the targets driven."""
    guard, open_position = getattr(robot, "_guard", None), robot.config.ros2_interface.gripper_open_position
    joints, gripper = measured(robot)
    legs = plan(guard, joints, reset, via, open_position, start_gripper=gripper)
    if len(legs) > 1:
        logger.info("The straight path to the reset pose is blocked by the workspace guard: going through the intermediate pose.")
    for i, target in enumerate(legs):
        if i > 0 and guard is not None:  # the arm stops within the homing tolerance of the last target, not on it
            joints, gripper = measured(robot)
            hit = blocked_at(guard, joints, target, open_position, start_gripper=gripper)
            if hit is not None:
                robot.hold("route blocked")
                raise RouteBlocked(f"From the intermediate pose the path to the reset pose is blocked {hit[0]:.0%} of the way "
                                   f"({hit[1]}). The arm is holding at the intermediate pose.")
        robot.go_home([float(v) for v in target])
    return legs

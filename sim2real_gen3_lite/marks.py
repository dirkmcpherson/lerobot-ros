"""The arm shows the operator where T1's shelf and object start marks go.

ON THE REAL ARM THIS MOVES THE ARM. The operator runs it, with a hand on the emergency
stop; it refuses to start there without ``--run.confirm_motion=true``:

    . gen3_lite_env.sh
    python -m sim2real_gen3_lite.marks --config_path=config/sim2real/t1_real_teacher.json \
        --policy_dir=exports/teacher_t1 --run.confirm_motion=true

A state teacher on the real arm is told where the object starts and where the shelf is
(``policy_runner``, ``privileged: known_start``). Those are positions in the arm's base
frame, and a tape measure from the base is good to a centimetre at best. The arm itself
is good to a millimetre, so it is used as the ruler. Both the shelf and the marks come
from the policy's contract.

  1. Shelf. The tool stops above the middle of where the shelf's top belongs, then above
     the middle of its two edges nearest the arm's reset pose. Slide the shelf under it.
  2. Marks. For each start mark of the contract's evaluation grid, the open gripper
     comes down around the spot. Stand the cylinder between the fingers, midway along
     the finger pads, and press Enter: the gripper closes on it (which centres it
     between the fingers), opens and rises. Draw around the cylinder's base and write
     the mark's number next to it. The marks set are the ones the runner will use
     (``runner.marks`` in the same configuration file; all of the grid if that is
     empty); ``--marks.marks='[0, 19]'`` sets only those.

The moves are ordinary ``Gen3LiteHil`` actions: the tool box, the speed limit and the
workspace guard of the configuration apply, and the arm is at the reset pose at the end.
Before the arm moves, the contract is checked against the robot configuration (as the
policy runner does) and every stop is checked to lie inside the configured tool box.
"""

import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from lerobot.robots import RobotConfig

from .contract import Contract, require_match
from .policy_runner import RunnerSettings
from .route import go_to_reset, require_no_homing_on_connect

logger = logging.getLogger(__name__)
CLOSE, STAY, OPEN = 0.0, 1.0, 2.0


@dataclass
class MarkSettings:
    # Tool height while travelling between spots, and while the fingers are around a mark (m).
    travel_z: float = 0.16
    mark_z: float = 0.055
    # Tool height above the shelf's top while pointing at it (the open fingertips are 2.2 cm below the tool point).
    shelf_clearance: float = 0.045
    tolerance_m: float = 0.002
    move_timeout_s: float = 30.0
    gripper_s: float = 1.5
    # A reading on the cylinder at or above this means it sat off-centre across the width
    # of the finger pads (closing centres it between the fingers only). On 9 Dec 2026 the
    # lab's cylinder read 0.570 to 0.575 centred and 0.60 to 0.61 off-centre.
    off_centre_reading: float = 0.59
    # Which grid marks to set (indices into the contract's evaluation grid). Empty: the
    # runner's (runner.marks of the same configuration file), or all of them.
    marks: list[int] = field(default_factory=list)
    shelf: bool = True
    reset_via: list[float] | None = None


def tool_position(robot) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([obs["ee.x"], obs["ee.y"], obs["ee.z"]], float)


# Share of the remaining distance commanded per step near the target. The arm answers a
# command over the next two or three periods (trajectory time plus lag), so a larger
# share overshoots: 1.0 went 6 to 10 mm past on a lagging arm.
APPROACH_GAIN = 0.3


def move_tool(robot, target, tolerance_m: float = 0.002, timeout_s: float = 30.0, gripper: float = STAY) -> np.ndarray:
    """Drive the tool to ``target`` (base frame, m) with ordinary actions, closing the loop
    on the measured tool position, and return where it ended. Full speed far away,
    slowing over the last 3 cm. Raises if a limit of the robot class keeps it from
    getting there."""
    from lerobot.utils.robot_utils import precise_sleep

    cfg = robot.config
    target = np.asarray(target, float)
    near, deadline = 0, time.monotonic() + timeout_s
    while True:
        tool = tool_position(robot)
        error = target - tool
        near = near + 1 if np.linalg.norm(error) < tolerance_m else 0
        if near >= 3:
            robot.hold("at the target")
            return tool
        if time.monotonic() > deadline:
            robot.hold("move timed out")
            raise RuntimeError(f"The tool stopped at {tool.round(3).tolist()}, {np.linalg.norm(error) * 1000:.0f} mm from "
                               f"{target.round(3).tolist()}: outside the tool box, or held back by the guard. Counters: {robot.counters()}")
        action = APPROACH_GAIN * error / cfg.ee_step_size_m
        action = action / max(1.0, float(np.linalg.norm(action)) / 0.95)  # a straight line, just under the step cap
        command = {"delta_x": float(action[0]), "delta_y": float(action[1]), "delta_z": float(action[2])}
        if cfg.use_gripper:
            command["gripper"] = gripper
        robot.send_action(command)
        precise_sleep(cfg.control_period_s)


def gripper(robot, code: float, seconds: float) -> float:
    """Hold the arm still and command the gripper for ``seconds``; returns its reading at the end."""
    from lerobot.utils.robot_utils import precise_sleep

    for _ in range(max(1, round(seconds / robot.config.control_period_s))):
        robot.send_action({"delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0, "gripper": code})
        precise_sleep(robot.config.control_period_s)
    reading = float(robot.get_observation()["gripper.pos"])
    robot.hold("gripper done")
    return reading


def shelf_stops(contract: Contract) -> list[tuple[str, np.ndarray]]:
    region = contract.start_region
    if "shelf_position" not in region or "shelf_size" not in region:
        raise ValueError("the contract's start_region has no shelf_position and shelf_size")
    centre, size = np.asarray(region["shelf_position"], float), np.asarray(region["shelf_size"], float)
    top = centre + [0.0, 0.0, size[2] / 2]
    return [("the middle of the shelf's top", top),
            ("the middle of the shelf's edge nearest the object marks (lower y)", top - [0.0, size[1] / 2, 0.0]),
            ("the middle of the shelf's edge at lower x (nearer the arm's base)", top - [size[0] / 2, 0.0, 0.0])]


def run(robot, contract: Contract, settings: MarkSettings | None = None, ask: Callable[[str], str] = input,
        say: Callable[[str], None] = print) -> list[dict]:
    """Visit the shelf and the marks on a connected robot. Returns one row per mark: its
    index, where it is, and what the gripper read closed on the object."""
    s = settings or MarkSettings()
    if not robot.config.use_gripper:
        raise ValueError("the marks are set by closing the gripper on the object: use_gripper must be true")
    reset = contract.command_path.get("reset_joint_positions")
    if reset is None:
        raise ValueError("the contract has no reset pose")
    grid = contract.evaluation_grid
    wanted = s.marks or list(range(len(grid)))
    if any(i < 0 or i >= len(grid) for i in wanted):
        raise ValueError(f"marks {wanted}: the contract's evaluation grid has {len(grid)} marks")
    command = contract.command_path
    middle = 0.5 * (command["gripper_open_position"] + command["gripper_close_position"])
    go = lambda xyz: move_tool(robot, xyz, s.tolerance_m, s.move_timeout_s, OPEN)  # noqa: E731
    rows: list[dict] = []
    # Every stop, checked against the configured tool box before anything moves.
    shelf = [(name, top + [0.0, 0.0, s.shelf_clearance]) for name, top in shelf_stops(contract)] if s.shelf else []
    lo, hi = np.asarray(robot.config.ee_bounds_min, float), np.asarray(robot.config.ee_bounds_max, float)
    stops = shelf + [(f"mark {i}", np.array([grid[i][0], grid[i][1], s.mark_z])) for i in wanted]
    for name, at in stops:
        if np.any(at < lo - 1e-9) or np.any(at > hi + 1e-9):
            raise ValueError(f"{name} at {np.round(at, 3).tolist()} is outside the tool box {lo.tolist()} .. {hi.tolist()}: nothing was commanded")
    if not lo[2] <= s.travel_z <= hi[2]:
        raise ValueError(f"the travel height {s.travel_z} m is outside the tool box's z range {lo[2]} .. {hi[2]}: nothing was commanded")
    go_to_reset(robot, reset, s.reset_via)
    try:
        if s.shelf:
            for name, above in shelf:
                go([above[0], above[1], s.travel_z])
                at = go(above)
                ask(f"The tool point is {s.shelf_clearance * 100:.1f} cm above {name} "
                    f"(x {at[0]:.3f}, y {at[1]:.3f} m). Line the shelf up under it, then press Enter. ")
                go([above[0], above[1], s.travel_z])
        for i in wanted:
            x, y = float(grid[i][0]), float(grid[i][1])
            go([x, y, s.travel_z])
            at = go([x, y, s.mark_z])
            ask(f"Mark {i} (x {x:.3f}, y {y:.3f} m): stand the cylinder between the fingers, in the middle of the pads' width, "
                "hands clear, then press Enter. ")
            reading = gripper(robot, CLOSE, s.gripper_s)
            held = bool(0.15 < reading < command["gripper_close_position"] - 0.1)
            off_centre = held and reading >= s.off_centre_reading
            gripper(robot, OPEN, s.gripper_s)
            if not held:
                say(f"  The gripper closed to {reading:.2f}: nothing between the fingers. Mark {i} is NOT set; run again with --marks.marks='[{i}]'.")
            elif off_centre:
                say(f"  The gripper stopped at {reading:.3f} on the object. {s.off_centre_reading:.2f} or more means the cylinder sat "
                    f"off-centre across the pads: mark {i} may be up to 2 cm out. Run again with --marks.marks='[{i}]'.")
            else:
                say(f"  The gripper stopped at {reading:.3f} on the object." + (
                    " That is wider than the lab's cylinder: is this the right object?" if reading < middle else ""))
            go([x, y, s.travel_z])
            if off_centre:
                ask("  Take the cylinder away without drawing around it, then press Enter. ")
            elif held:
                ask(f"  Mark {i} is set. Draw around the cylinder's base, write {i} beside it, take the cylinder away, then press Enter. ")
            rows.append({"mark": i, "x": x, "y": y, "tool_x": float(at[0]), "tool_y": float(at[1]), "gripper_on_object": reading,
                         "set": held and not off_centre, "off_centre": off_centre})
    finally:
        robot.hold("marks done")
    go_to_reset(robot, reset, s.reset_via)
    return rows


# ---------------------------------------------------------------------- command line


@dataclass
class MarksCliConfig:
    robot: RobotConfig
    policy_dir: str = ""
    marks: MarkSettings = field(default_factory=MarkSettings)
    # The policy runner's block of the same configuration file; reset_via and marks are read from it.
    runner: RunnerSettings = field(default_factory=RunnerSettings)


def main() -> None:
    from pathlib import Path

    from lerobot.configs import parser
    from lerobot.robots import make_robot_from_config

    from hilserl_gen3_lite.settings import pop_run_settings, require_motion_confirmation

    run_settings, sys.argv = pop_run_settings()
    import lerobot_robot_ros  # noqa: F401  (registers the robot types before parsing)

    @parser.wrap()
    def cli(cfg: MarksCliConfig) -> None:
        logging.basicConfig(level=logging.INFO)
        if not cfg.policy_dir:
            raise SystemExit("Pass --policy_dir=<directory with contract.json>: the shelf and the marks come from the contract.")
        contract = Contract.load(Path(cfg.policy_dir) / "contract.json")
        if cfg.marks.reset_via is None:
            cfg.marks.reset_via = cfg.runner.reset_via
        if not cfg.marks.marks:
            cfg.marks.marks = list(cfg.runner.marks)
        require_motion_confirmation(cfg.robot, run_settings)
        require_no_homing_on_connect(cfg.robot)
        robot = make_robot_from_config(cfg.robot)
        urdf = cfg.robot.urdf_path
        if urdf is None:
            from lerobot_backends.ros2.workspace_guard import gen3_lite_urdf

            urdf = gen3_lite_urdf()
        accept = cfg.runner.accept_mismatch if str(cfg.robot.type).endswith("_fake") else []
        require_match(contract, cfg.robot, urdf, robot.state_keys, Path(cfg.policy_dir) / contract.policy_file, accept)
        robot.connect()
        try:
            rows = run(robot, contract, cfg.marks)
        finally:
            robot.disconnect()
        missed, off = [r["mark"] for r in rows if not r["set"]], [r["mark"] for r in rows if r["off_centre"]]
        print(f"{len(rows) - len(missed)} of {len(rows)} marks set." + (f" Not set: {missed}." if missed else "")
              + (f" Of those, the cylinder was off-centre at {off}." if off else ""))
        print(f"robot limit counters: {robot.counters()}")

    cli()


if __name__ == "__main__":
    main()

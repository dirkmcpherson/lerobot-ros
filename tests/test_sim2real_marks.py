"""The arm as a ruler: pointing at the shelf and setting the object start marks. Fake arm."""

import numpy as np
import pytest

from lerobot_robot_ros import FakeArmBackend, Gen3LiteHil
from sim2real_gen3_lite import t1_task
from sim2real_gen3_lite.marks import MarkSettings, move_tool, run, shelf_stops, tool_position

from .test_sim2real_contract_runner import config, t1_contract

TOP_DOWN = list(t1_task.TOP_DOWN)
GRID = [[0.26, 0.06, 0.043], [0.32, 0.10, 0.043], [0.38, 0.14, 0.043]]


class StopsOnCylinder(FakeArmBackend):
    """The fake gripper cannot close past 0.57: the lab's cylinder is between the fingers."""

    def send_action(self, action):
        if "gripper.pos" in action:
            action = {**action, "gripper.pos": min(float(action["gripper.pos"]), 0.57)}
        return super().send_action(action)


def t1_robot(urdf_path, kinematics, tmp_path, backend=StopsOnCylinder):
    cfg = config(urdf_path, tmp_path, cameras={}, reset_joint_positions=TOP_DOWN,
                 ee_bounds_min=list(t1_task.TOOL_BOX[0]), ee_bounds_max=list(t1_task.TOOL_BOX[1]))
    robot = Gen3LiteHil(cfg, backend=backend(cfg, start_joints=TOP_DOWN), kinematics=kinematics)
    robot.connect()
    return robot


def contract(urdf_path):
    c = t1_contract(urdf_path)
    c.evaluation_grid = GRID
    c.start_region = {"shelf_position": list(t1_task.SHELF_POSITION), "shelf_size": list(t1_task.SHELF_SIZE)}
    return c


def test_the_arm_points_at_the_shelf_and_sets_each_mark(urdf_path, kinematics, tmp_path):
    robot = t1_robot(urdf_path, kinematics, tmp_path)
    asked = []
    said = []
    try:
        rows = run(robot, contract(urdf_path), MarkSettings(gripper_s=0.1), say=said.append,
                   ask=lambda text: asked.append((text, tool_position(robot), robot.backend.gripper)) or "")
        end = tool_position(robot)
    finally:
        robot.disconnect()
    shelf, marks = asked[:3], asked[3:]
    top = np.array(t1_task.SHELF_POSITION) + [0.0, 0.0, t1_task.SHELF_SIZE[2] / 2]
    for (text, tool, _), (_, stop) in zip(shelf, shelf_stops(contract(urdf_path)), strict=True):
        assert "Line the shelf up" in text
        np.testing.assert_allclose(tool, stop + [0.0, 0.0, 0.045], atol=0.002)
    np.testing.assert_allclose(shelf[0][1][:2], top[:2], atol=0.002)
    assert len(marks) == 2 * len(GRID)
    for i, (x, y, _) in enumerate(GRID):
        text, tool, grip = marks[2 * i]  # fingers open around the mark, waiting for the cylinder
        assert f"Mark {i}" in text and grip == pytest.approx(0.0)
        np.testing.assert_allclose(tool, [x, y, 0.055], atol=0.002)
        text, tool, grip = marks[2 * i + 1]  # set: gripper open again, tool up out of the way
        assert "Draw around" in text and grip == pytest.approx(0.0) and tool[2] == pytest.approx(0.16, abs=0.002)
    assert [r["set"] for r in rows] == [True] * 3 and all(r["gripper_on_object"] == pytest.approx(0.57) for r in rows)
    assert len(said) == 3 and all("stopped at 0.570 on the object" in line and "wider" not in line for line in said)
    np.testing.assert_allclose(end, kinematics.fk(TOP_DOWN)[0], atol=0.002)  # back at the reset pose
    counters = robot.counters()  # the moves ask for nothing the robot class has to shorten
    assert counters["box_clipped_commands"] == 0 and counters["clipped_commands"] == 0 and counters["guard_blocks"] == 0


def test_a_mark_is_not_set_when_the_gripper_closes_on_nothing_and_a_spot_outside_the_tool_box_is_refused(urdf_path, kinematics, tmp_path):
    robot = t1_robot(urdf_path, kinematics, tmp_path, backend=FakeArmBackend)
    said = []
    try:
        rows = run(robot, contract(urdf_path), MarkSettings(gripper_s=0.1, marks=[1], shelf=False), ask=lambda text: "", say=said.append)
        assert [(r["mark"], r["set"]) for r in rows] == [(1, False)] and "NOT set" in said[0]
        with pytest.raises(ValueError, match="evaluation grid has 3 marks"):
            run(robot, contract(urdf_path), MarkSettings(marks=[7]), ask=lambda text: "")
        with pytest.raises(RuntimeError, match="outside the tool box"):
            move_tool(robot, [0.50, 0.15, 0.20], timeout_s=1.0)  # the box ends at x 0.40
        assert tool_position(robot)[0] == pytest.approx(0.40, abs=0.002)
    finally:
        robot.disconnect()


def test_at_the_real_limits_on_a_lagging_arm_the_arm_is_still_while_it_waits_and_the_mark_is_where_it_should_be(urdf_path, kinematics, tmp_path):
    """The robot class's own limits (10 Hz, 0.1 m/s, 0.3 s watchdog) and an arm that lags
    like the real one under the streaming yaml. While the operator's hand is at the
    gripper nothing is commanded and the gripper is open; it closes only after Enter."""
    import time

    from lerobot_robot_ros import Gen3LiteHilFakeConfig
    from sim2real_gen3_lite.control_model.trajectory import ActuatorConfig, TrajectoryConfig
    from sim2real_gen3_lite.sysid.dynamic_backend import DynamicArmBackend

    cfg = Gen3LiteHilFakeConfig(urdf_path=urdf_path, calibration_dir=tmp_path, cameras={}, reset_joint_positions=TOP_DOWN,
                                use_gripper=True, ee_bounds_min=list(t1_task.TOOL_BOX[0]), ee_bounds_max=list(t1_task.TOOL_BOX[1]))
    assert cfg.max_ee_speed_m_s == 0.1 and cfg.control_period_s == 0.1  # the defaults the arm runs with
    backend = DynamicArmBackend(cfg, start_joints=TOP_DOWN, trajectory=TrajectoryConfig(cfg.action_time_from_start_sec, "desired", "linear"),
                                actuator=ActuatorConfig(0.01, 12.0, 0.6), gripper_speed=1.5, gripper_stop=0.57)
    robot = Gen3LiteHil(cfg, backend=backend, kinematics=kinematics)
    robot.connect()
    waits, seen = [], []
    observe = robot.get_observation

    def watched():
        obs = observe()
        seen.append([obs["ee.x"], obs["ee.y"], obs["ee.z"]])
        return obs

    robot.get_observation = watched

    def operator(text):
        sent, tool, grip = len(backend.sent), tool_position(robot), backend.gripper
        time.sleep(0.6)  # twice the watchdog's limit, hand at the gripper
        waits.append({"text": text, "commands": len(backend.sent) - sent, "drift": float(np.linalg.norm(tool_position(robot) - tool)),
                      "gripper_before": grip, "gripper_after": backend.gripper, "tool": tool})
        return ""

    try:
        rows = run(robot, contract(urdf_path), MarkSettings(marks=[1], shelf=False), ask=operator, say=lambda text: None)
        counters = robot.counters()
    finally:
        robot.disconnect()
    place, done = waits
    assert "stand the cylinder" in place["text"] and "Draw around" in done["text"]
    for wait in waits:
        assert wait["commands"] == 0 and wait["drift"] < 0.0005
        assert wait["gripper_before"] < 0.05 and wait["gripper_after"] < 0.05  # open before Enter and still open after the wait
    np.testing.assert_allclose(place["tool"], [GRID[1][0], GRID[1][1], 0.055], atol=0.002)
    seen = np.array(seen)  # the approach does not overshoot: never below the mark height, never past the mark sideways
    assert seen[:, 2].min() > 0.055 - 0.003
    low = seen[seen[:, 2] < 0.10]
    assert np.abs(low[:, :2] - GRID[1][:2]).max() < 0.004
    assert rows[0]["set"] and not rows[0]["off_centre"] and rows[0]["gripper_on_object"] == pytest.approx(0.57, abs=0.01)
    assert counters["watchdog_trips"] == 0 and counters["guard_blocks"] == 0 and counters["box_clipped_commands"] == 0


def test_a_cylinder_gripped_off_centre_across_the_pads_does_not_set_its_mark(urdf_path, kinematics, tmp_path):
    """Closing centres the cylinder between the fingers, not across them. The reading says
    which: 0.570 to 0.575 centred and 0.60 to 0.61 off-centre on the arm (9 Dec 2026)."""

    class Cylinder(FakeArmBackend):
        stop = 0.605

        def send_action(self, action):
            if "gripper.pos" in action:
                action = {**action, "gripper.pos": min(float(action["gripper.pos"]), self.stop)}
            return super().send_action(action)

    robot = t1_robot(urdf_path, kinematics, tmp_path, backend=Cylinder)
    asked, said = [], []
    settings = MarkSettings(marks=[1], shelf=False, gripper_s=0.1)
    try:
        off = run(robot, contract(urdf_path), settings, ask=lambda text: asked.append(text) or "", say=said.append)
        robot.backend.stop = 0.572
        centred = run(robot, contract(urdf_path), settings, ask=lambda text: asked.append(text) or "", say=said.append)
    finally:
        robot.disconnect()
    assert off[0]["off_centre"] and not off[0]["set"] and off[0]["gripper_on_object"] == pytest.approx(0.605, abs=0.002)
    assert "off-centre across the pads" in said[0] and "--marks.marks='[1]'" in said[0] and "without drawing" in asked[1]
    assert centred[0]["set"] and not centred[0]["off_centre"] and "off-centre" not in said[1] and "Draw around" in asked[3]

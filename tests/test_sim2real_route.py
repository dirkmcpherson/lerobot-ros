"""Getting to the reset pose: the route is checked against the workspace guard before
anything moves, and the policy runner checks everything else before it connects.
No hardware; the mesh-guard tests need the kortex meshes, not ROS."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot_robot_ros import FakeArmBackend, Gen3LiteHil, Gen3LiteHilConfig
from sim2real_gen3_lite import t1_task
from sim2real_gen3_lite.contract import ContractMismatch
from sim2real_gen3_lite.policy_runner import (
    KnownStartObject,
    RunnerCliConfig,
    RunnerSettings,
    check_before_connecting,
    check_policy_output,
    load_policy,
    start,
)
from sim2real_gen3_lite.route import RouteBlocked, blocked_at, go_to_reset, plan, require_no_homing_on_connect

from .conftest import KORTEX_SRC, START_JOINTS
from .test_sim2real_contract_runner import config, export

TOP_DOWN = list(t1_task.TOP_DOWN)
KINOVA_HOME = [0.0, -0.282, 1.315, -0.003, -1.047, 0.0]
CONFIGS = Path(__file__).parents[1] / "config" / "sim2real"
needs_meshes = pytest.mark.skipif(not (KORTEX_SRC / "kortex_description").is_dir(), reason="kortex_description meshes not found")


class WallGuard:
    """Refuses the band 0.7 < joint_4 < 1.1 unless joint_2 is below -0.7: the straight
    path from START_JOINTS to TOP_DOWN crosses it, a detour with joint_2 low does not."""

    def assess(self, arm, gripper=0.0):
        q = np.asarray(arm, float)
        inside = 0.7 < q[3] < 1.1 and q[1] > -0.7
        depth = min(q[3] - 0.7, 1.1 - q[3]) if inside else 0.0
        return (depth, f"wall, {depth:.2f} in") if inside else (0.0, "")


DETOUR = [0.0, -1.5, 1.8, 0.9, 0.0, -0.7]


def test_a_route_is_direct_when_clear_through_the_intermediate_pose_when_not_and_refused_otherwise():
    guard = WallGuard()
    where, why = blocked_at(guard, START_JOINTS, TOP_DOWN)
    assert 0.3 < where < 0.4 and why.startswith("wall")  # joint_4 reaches 0.7 a third of the way
    assert blocked_at(guard, START_JOINTS, DETOUR) is None and blocked_at(guard, DETOUR, TOP_DOWN) is None
    assert [leg.tolist() for leg in plan(guard, START_JOINTS, TOP_DOWN, DETOUR)] == [DETOUR, TOP_DOWN]
    assert [leg.tolist() for leg in plan(guard, DETOUR, TOP_DOWN, DETOUR)] == [TOP_DOWN]  # clear: no detour
    assert [leg.tolist() for leg in plan(None, START_JOINTS, TOP_DOWN)] == [TOP_DOWN]  # no guard, nothing to check
    with pytest.raises(RouteBlocked, match="names no intermediate pose"):
        plan(guard, START_JOINTS, TOP_DOWN)
    with pytest.raises(RouteBlocked, match="so is the path to the intermediate pose"):
        plan(guard, START_JOINTS, TOP_DOWN, via=[0.0, -0.5, 1.8, 0.9, 0.0, -0.7])  # this one sits in the wall
    # Starting inside a violation, a path that only leaves it is clear (the robot class allows it).
    inside = [0.0, -0.5, 1.8, 0.75, 0.0, 0.0]
    assert blocked_at(guard, inside, [0.0, -0.5, 1.8, 0.2, 0.0, 0.0]) is None
    assert blocked_at(guard, inside, [0.0, -0.5, 1.8, 1.5, 0.0, 0.0]) is not None  # deeper first


def distance_to_segment(q, a, b) -> float:
    a, b, q = np.asarray(a, float), np.asarray(b, float), np.asarray(q, float)
    t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
    return float(np.linalg.norm(q - (a + t * (b - a))))


def test_go_to_reset_takes_the_detour_and_commands_nothing_when_no_route_is_clear(make_robot):
    # 0.9 rad/s: waypoints 0.09 rad apart, under the per-joint cap, so the arm is driven
    # along the straight joint lines that were checked and not along a capped shortcut.
    robot = make_robot(home_speed=0.9)
    robot._guard = WallGuard()
    legs = go_to_reset(robot, TOP_DOWN, DETOUR)
    assert len(legs) == 2 and robot.blocked_commands == 0
    np.testing.assert_allclose(robot.backend.joints, TOP_DOWN, atol=1e-6)
    driven = np.array([[c[f"joint_{i}.pos"] for i in range(1, 7)] for c in robot.backend.sent])
    assert len(driven) > 20
    off_route = [min(distance_to_segment(q, START_JOINTS, DETOUR), distance_to_segment(q, DETOUR, TOP_DOWN)) for q in driven]
    assert max(off_route) < 1e-6
    assert all(WallGuard().assess(q)[0] == 0.0 for q in driven)

    robot = make_robot(home_speed=0.9)
    robot._guard = WallGuard()
    sent = len(robot.backend.sent)
    with pytest.raises(RouteBlocked):
        go_to_reset(robot, TOP_DOWN)
    assert len(robot.backend.sent) == sent
    np.testing.assert_allclose(robot.backend.joints, START_JOINTS, atol=1e-9)


@needs_meshes
def test_the_real_guard_blocks_home_to_reset_and_passes_the_route_through_the_task_pose(urdf_path):
    """What stopped the first run on the arm (9 Dec 2026), and the route used instead."""
    from sim2real_gen3_lite.guard_replay import make_guard

    guard = make_guard(urdf_path, str(KORTEX_SRC))
    where, why = blocked_at(guard, KINOVA_HOME, TOP_DOWN)
    assert "outside workspace box" in why and where < 0.2  # stopped within the first fifth of the path
    assert blocked_at(guard, TOP_DOWN, KINOVA_HOME) is not None
    assert [leg.tolist() for leg in plan(guard, KINOVA_HOME, TOP_DOWN, t1_task.RESET_VIA)] == [list(t1_task.RESET_VIA), TOP_DOWN]
    assert len(plan(guard, TOP_DOWN, TOP_DOWN, t1_task.RESET_VIA)) == 1
    assert len(plan(guard, list(t1_task.RESET_VIA), TOP_DOWN, t1_task.RESET_VIA)) == 1


@needs_meshes
@pytest.mark.parametrize("name, via_in", [("t1_sysid.json", None), ("t1_real_teacher.json", "runner")])
def test_shipped_real_arm_configs_reach_the_reset_pose_through_their_own_guard(urdf_path, name, via_in):
    from lerobot.robots import RobotConfig

    from sim2real_gen3_lite.guard_replay import make_guard

    body = json.loads((CONFIGS / name).read_text())
    via = (body[via_in] if via_in else body)["reset_via"]
    assert via == list(t1_task.RESET_VIA)
    robot = dict(body["robot"])
    cfg = RobotConfig.get_choice_class(robot.pop("type"))(**robot)
    assert cfg.home_on_connect is False  # connecting must not move the arm: the route does, after its check
    guard = make_guard(urdf_path, str(KORTEX_SRC), cfg)
    for start_pose in (KINOVA_HOME, via, cfg.reset_joint_positions):
        legs = plan(guard, start_pose, cfg.reset_joint_positions, via)
        assert legs[-1].tolist() == list(cfg.reset_joint_positions)


# ----------------------------------------------------------------------- the runner's order


def test_the_runner_refuses_a_mismatch_before_it_connects(urdf_path, kinematics, tmp_path):
    """Connecting homes the real arm. A policy that does not match must be refused first."""
    cfg = config(urdf_path, tmp_path, home_on_connect=True, home_position=TOP_DOWN)
    out = export(tmp_path, cfg, urdf_path)
    made = []

    def make_robot(robot_cfg):
        made.append(Gen3LiteHil(robot_cfg, backend=FakeArmBackend(robot_cfg, start_joints=START_JOINTS), kinematics=kinematics))
        return made[-1]

    other = config(urdf_path, tmp_path, home_on_connect=True, home_position=TOP_DOWN, ee_bounds_max=[0.40, 0.28, 0.30])
    with pytest.raises(ContractMismatch, match="box_max"):
        start(RunnerCliConfig(robot=other, policy_dir=str(out), runner=RunnerSettings(episodes=1, success="none")), tmp_path / "run", make_robot)
    assert not made[-1].is_connected and made[-1].backend.sent == []
    np.testing.assert_allclose(made[-1].backend.joints, START_JOINTS)

    # The same call with the matching configuration connects (and homes) and runs.
    results = start(RunnerCliConfig(robot=cfg, policy_dir=str(out), runner=RunnerSettings(episodes=1, success="none", reset_wait_s=0.0)),
                    tmp_path / "run", make_robot)
    assert len(results) == 1 and not results[0].aborted and len(made[-1].backend.sent) > 0


def test_differences_are_accepted_on_the_fake_arm_only_and_the_policy_must_fit_the_contract(urdf_path, tmp_path):
    cfg = config(urdf_path, tmp_path)
    contract, policy, path = load_policy(export(tmp_path, cfg, urdf_path))

    class Stub:
        state_keys = contract.observation.state_keys

    real = Gen3LiteHilConfig(urdf_path=urdf_path)
    with pytest.raises(ContractMismatch, match="fake arm only"):
        check_before_connecting(contract, policy, Stub(), real, path, RunnerSettings(accept_mismatch=["command_path.guard.enabled"]))
    assert check_before_connecting(contract, policy, Stub(), cfg, path, RunnerSettings()) == []

    class ThreeNumbers(torch.nn.Module):
        def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.zeros(1, 3)

    with pytest.raises(ContractMismatch, match="returned shape"):
        check_policy_output(contract, torch.jit.script(ThreeNumbers()))


def test_episodes_cycle_through_the_chosen_marks_and_a_mark_outside_the_grid_is_refused_before_connecting(urdf_path, kinematics, tmp_path):
    import csv

    cfg = config(urdf_path, tmp_path)
    grid = [[0.26, 0.06, 0.043], [0.30, 0.10, 0.043], [0.34, 0.12, 0.043], [0.38, 0.14, 0.043]]
    out = export(tmp_path, cfg, urdf_path, evaluation_grid=grid)
    made = []

    def make_robot(robot_cfg):
        made.append(Gen3LiteHil(robot_cfg, backend=FakeArmBackend(robot_cfg, start_joints=START_JOINTS), kinematics=kinematics))
        return made[-1]

    settings = RunnerSettings(episodes=5, episode_s=0.3, success="none", reset_wait_s=0.0, marks=[3, 0])
    start(RunnerCliConfig(robot=cfg, policy_dir=str(out), runner=settings), tmp_path / "run", make_robot)
    rows = list(csv.DictReader((tmp_path / "run" / "episodes.csv").open()))
    assert [int(r["grid_index"]) for r in rows] == [3, 0, 3, 0, 3]
    assert [json.loads(r["object_start"]) for r in rows[:2]] == [grid[3], grid[0]]

    settings = RunnerSettings(episodes=1, success="none", marks=[4])
    with pytest.raises(ValueError, match="evaluation grid has 4 marks"):
        start(RunnerCliConfig(robot=cfg, policy_dir=str(out), runner=settings), tmp_path / "run2", make_robot)
    assert not made[-1].is_connected and made[-1].backend.sent == []


def test_the_shipped_arm_run_uses_marks_whose_outlines_do_not_overlap():
    """Corners and middle of the 5 by 4 grid the exporter writes over the start region."""
    marks = json.loads((CONFIGS / "t1_real_teacher.json").read_text())["runner"]["marks"]
    xs, ys = np.linspace(*t1_task.START_X, 5), np.linspace(*t1_task.START_Y, 4)
    spots = np.array([[xs[m // 4], ys[m % 4]] for m in marks])
    gaps = np.linalg.norm(spots[:, None] - spots[None], axis=-1)[np.triu_indices(len(marks), 1)]
    assert len(set(marks)) == len(marks) and gaps.min() > 2 * t1_task.OBJECT_RADIUS + 0.01
    for corner in ([xs[0], ys[0]], [xs[0], ys[-1]], [xs[-1], ys[0]], [xs[-1], ys[-1]]):
        assert np.abs(spots - corner).sum(axis=1).min() < 1e-9


def test_the_known_start_object_follows_from_the_step_the_fingers_stopped():
    """The stall takes three still readings to confirm. If the arm starts lifting during
    them, the object has been rising with it since the fingers stopped."""
    start_at = np.array([0.30, 0.10, 0.043])
    obj = KnownStartObject(start_at, 0.0, 0.85)
    tool = start_at + [0.0, 0.0, 0.02]
    for g in (0.2, 0.45, 0.57):  # closing; the last reading is on the cylinder
        np.testing.assert_allclose(obj.update(tool, g, 0.0), start_at)
    for lift in (0.01, 0.02):  # two still readings while the arm lifts: not yet confirmed
        np.testing.assert_allclose(obj.update(tool + [0.0, 0.0, lift], 0.57, 0.0), start_at)
    np.testing.assert_allclose(obj.update(tool + [0.0, 0.0, 0.03], 0.57, 0.0), start_at + [0.0, 0.0, 0.03])
    np.testing.assert_allclose(obj.update(tool + [0.02, 0.0, 0.05], 0.57, 0.0), start_at + [0.02, 0.0, 0.05])
    released = obj.update(tool + [0.02, 0.0, 0.05], 0.4, 2.0).copy()
    np.testing.assert_allclose(obj.update(tool + [0.02, 0.0, 0.10], 0.1, 2.0), released)


def test_the_route_check_uses_the_gripper_as_it_is_for_the_start_and_open_for_the_path():
    """``go_home`` commands waypoints with the gripper open and compares the first with
    the arm as measured. A start that violates only with the fingers open is not a
    violation to leave: the first waypoint is no better, and the move would be blocked."""

    class OpenFingersHit:  # violates wherever joint_1 < 0.5 with the gripper open (0.0); never when closed
        def assess(self, arm, gripper=0.0):
            hit = arm[0] < 0.5 and gripper < 0.1
            return (0.01, "fingers") if hit else (0.0, "")

    a, b = [0.0] * 6, [0.3, 0, 0, 0, 0, 0]
    assert blocked_at(OpenFingersHit(), a, b, gripper=0.0) is not None                      # open all along: no better than the start
    assert blocked_at(OpenFingersHit(), a, b, gripper=0.0, start_gripper=0.8) is not None   # closed now: the first open waypoint is new
    assert blocked_at(OpenFingersHit(), a, [0.6, 0, 0, 0, 0, 0], gripper=0.8, start_gripper=0.8) is None


def test_the_second_leg_is_checked_again_from_where_the_arm_stopped(make_robot):
    """Something that appears on the second leg after the plan was made (here: a guard
    that changes its mind) stops the move at the intermediate pose, held, before the leg
    is commanded."""
    robot = make_robot(home_speed=0.9)

    class ClosesBehind(WallGuard):
        closed = False

        def assess(self, arm, gripper=0.0):
            q = np.asarray(arm, float)
            if self.closed and q[1] > -1.4:  # everything above the detour pose is now refused
                return 0.05, "closed behind"
            return super().assess(arm, gripper)

    guard = robot._guard = ClosesBehind()
    original = robot.go_home

    def go_home_then_close(position=None):
        original(position)
        guard.closed = True

    robot.go_home = go_home_then_close
    with pytest.raises(RouteBlocked, match="holding at the intermediate pose"):
        go_to_reset(robot, TOP_DOWN, DETOUR)
    np.testing.assert_allclose(robot.backend.joints, DETOUR, atol=1e-6)
    assert robot.blocked_commands == 0


def test_entry_points_refuse_a_real_arm_configuration_that_moves_on_connect(urdf_path, tmp_path):
    require_no_homing_on_connect(Gen3LiteHilConfig(urdf_path=urdf_path, home_on_connect=False))
    require_no_homing_on_connect(config(urdf_path, tmp_path, home_on_connect=True))  # the fake arm: nothing to protect
    real = Gen3LiteHilConfig(urdf_path=urdf_path)
    assert real.home_on_connect is True  # the class default, which the shipped task configurations turn off
    with pytest.raises(RouteBlocked, match="home_on_connect is true"):
        require_no_homing_on_connect(real)
    contract, policy, path = load_policy(export(tmp_path, config(urdf_path, tmp_path), urdf_path))

    class Stub:
        state_keys = contract.observation.state_keys

    with pytest.raises(RouteBlocked, match="home_on_connect is true"):
        check_before_connecting(contract, policy, Stub(), real, path, RunnerSettings())


@pytest.mark.parametrize("settings, fields, message", [
    (dict(privileged="known_start"), {}, "no privileged_keys"),
    (dict(privileged="none"), dict(privileged=True), "needs privileged inputs"),
    (dict(privileged="known_start"), dict(privileged=True), "needs an evaluation grid"),
    (dict(privileged="known_start"), dict(privileged=True, evaluation_grid=[[0.3, 0.1, 0.04]]), "no shelf_top"),
    (dict(privileged="task_state"), dict(privileged=True), "need a backend with task_state"),
    (dict(success="task_state"), {}, "need a backend with task_state"),
    (dict(privileged="camera"), {}, "privileged is"),
])
def test_settings_that_cannot_run_are_refused_before_the_arm_is_connected(urdf_path, kinematics, tmp_path, settings, fields, message):
    """Each of these used to surface after connect() or after the move to the reset pose."""
    from sim2real_gen3_lite.contract import Contract

    cfg = config(urdf_path, tmp_path, home_on_connect=True, home_position=TOP_DOWN)
    out = export(tmp_path, cfg, urdf_path, **{k: v for k, v in fields.items() if k != "privileged"})
    if fields.get("privileged"):  # the policy takes privileged inputs
        contract = Contract.load(out / "contract.json")
        contract.observation.privileged_keys = ["object_minus_tool.x"]
        contract.save(out / "contract.json")
    made = []

    def make_robot(robot_cfg):
        made.append(Gen3LiteHil(robot_cfg, backend=FakeArmBackend(robot_cfg, start_joints=START_JOINTS), kinematics=kinematics))
        return made[-1]

    runner = RunnerSettings(**{"episodes": 1, "success": "none", **settings})
    with pytest.raises(ValueError, match=message):
        start(RunnerCliConfig(robot=cfg, policy_dir=str(out), runner=runner), tmp_path / "run", make_robot)
    assert not made[-1].is_connected and made[-1].backend.sent == []
    np.testing.assert_allclose(made[-1].backend.joints, START_JOINTS)


def test_the_tracker_keeps_closing_after_one_close_drops_what_slips_and_regrasps_where_the_tool_is():
    start_at = np.array([0.30, 0.10, 0.043])
    tool = start_at + [0.0, 0.0, 0.02]
    up = np.array([0.0, 0.0, 0.10])

    def grasp(obj, command_after_first=1.0):  # one "close", then "stay": the robot class keeps closing
        obj.update(tool, 0.2, 0.0)
        for g in (0.45, 0.57, 0.57, 0.57, 0.57):
            obj.update(tool, g, command_after_first)
        return obj

    held = grasp(KnownStartObject(start_at, 0.0, 0.85))
    np.testing.assert_allclose(held.update(tool + up, 0.57, 1.0), start_at + up)

    # One "open" the reading does not show yet, then "close" again, 10 cm up: the object
    # is where it was let go, and follows from there. It is not moved a second time.
    obj = grasp(KnownStartObject(start_at, 0.0, 0.85))
    obj.update(tool + up, 0.57, 1.0)
    np.testing.assert_allclose(obj.update(tool + up, 0.57, 2.0), start_at + up)
    for _ in range(5):
        at = obj.update(tool + up, 0.57, 0.0).copy()
    np.testing.assert_allclose(at, start_at + up)
    np.testing.assert_allclose(obj.update(tool + up + [0.03, 0.0, 0.0], 0.57, 1.0), start_at + up + [0.03, 0.0, 0.0])

    # The fingers close the rest of the way while carrying: it slipped out, and stays behind.
    obj = grasp(KnownStartObject(start_at, 0.0, 0.85))
    carried = obj.update(tool + up, 0.57, 1.0).copy()
    obj.update(tool + up, 0.70, 1.0)
    np.testing.assert_allclose(obj.update(tool + up + [0.05, 0.0, 0.0], 0.83, 1.0), carried)
    np.testing.assert_allclose(obj.update(tool + up + [0.10, 0.0, 0.0], 0.83, 1.0), carried)


def test_with_a_held_offset_the_object_is_where_the_fingers_are_not_where_it_stood(urdf_path, kinematics, tmp_path, monkeypatch):
    """A teacher closes the gripper while the arm is still sweeping and drags the object
    with it. Once the gripper has stalled on the object, it is in the hand: the contract's
    held offset from the tool point, wherever the mark was."""
    start_at, held = np.array([0.30, 0.10, 0.043]), np.array([-0.001, 0.0, -0.02])
    obj = KnownStartObject(start_at, 0.0, 0.85, held_offset=held)
    tool = start_at + [0.0, 0.0, 0.02]
    for i, g in enumerate((0.2, 0.45, 0.575, 0.58, 0.58, 0.58)):  # closing while the tool moves 5 mm a step in x
        at = obj.update(tool + [0.005 * i, 0.0, 0.0], g, 0.0).copy()
    np.testing.assert_allclose(at, tool + [0.025, 0.0, 0.0] + held)  # 2.5 cm from the mark, in the hand
    np.testing.assert_allclose(obj.update(tool + [0.05, 0.03, 0.10], 0.58, 1.0), tool + [0.05, 0.03, 0.10] + held)
    released = obj.update(tool + [0.05, 0.03, 0.10], 0.4, 2.0).copy()
    np.testing.assert_allclose(obj.update(tool + [0.05, 0.03, 0.15], 0.0, 2.0), released)

    # The runner hands the contract's value to the tracker.
    import sim2real_gen3_lite.policy_runner as runner_module
    from sim2real_gen3_lite.contract import Contract

    cfg = config(urdf_path, tmp_path)
    out = export(tmp_path, cfg, urdf_path, evaluation_grid=[[0.30, 0.10, 0.043]],
                 start_region={"shelf_top": [0.32, 0.24, 0.08], "held_offset": held.tolist()})
    contract = Contract.load(out / "contract.json")
    contract.observation.privileged_keys = ["object_minus_tool.x"]
    contract.save(out / "contract.json")
    built = []

    class Spy(KnownStartObject):
        def __init__(self, *args, **kwargs):
            built.append(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(runner_module, "KnownStartObject", Spy)
    robot = Gen3LiteHil(cfg, backend=FakeArmBackend(cfg, start_joints=START_JOINTS), kinematics=kinematics)
    settings = RunnerSettings(episodes=1, episode_s=0.3, success="none", reset_wait_s=0.0, privileged="known_start")
    start(RunnerCliConfig(robot=cfg, policy_dir=str(out), runner=settings), tmp_path / "run", lambda robot_cfg: robot)
    assert built == [{"held_offset": held.tolist()}]


def test_the_shipped_policy_passes_every_check_the_runner_makes_before_it_connects_to_the_real_arm(urdf_path):
    """The policy, the real-arm configuration and the replays that
    docs/GEN3_LITE_ARM_SESSION_2.md names, as they are in the repository."""
    import dataclasses

    import draccus

    from sim2real_gen3_lite.guard_replay import robot_config

    body = json.loads((CONFIGS / "t1_real_teacher.json").read_text())
    # The driver's own URDF needs ROS; the fixture has the same chain (the signature in the contract is checked below).
    cfg = dataclasses.replace(robot_config(CONFIGS / "t1_real_teacher.json"), urdf_path=urdf_path)
    assert cfg.type == "gen3_lite_hil"
    settings = draccus.decode(RunnerSettings, body["runner"])
    contract, policy, path = load_policy(CONFIGS / "policies" / "teacher_t1_run6")
    robot = object.__new__(Gen3LiteHil)  # the real class's observation keys, without its ROS backend
    robot.config = cfg
    assert check_before_connecting(contract, policy, robot, cfg, path, settings) == []  # no difference, none accepted

    assert settings.privileged == "known_start"
    # The cylinder's centre under the tool point, the tool point no higher above the cylinder's top than the fingertips reach.
    held = np.array(contract.start_region["held_offset"])
    assert np.abs(held[:2]).max() < 0.01 and -(t1_task.OBJECT_HEIGHT / 2 + 0.025) < held[2] < 0
    assert contract.start_region["object_radius"] == t1_task.OBJECT_RADIUS
    for mark in settings.marks:
        meta = json.loads(str(np.load(CONFIGS / "replay" / f"t1_run6_mark{mark}.npz")["meta"]))
        assert meta["contract_hash"] == contract.content_hash() and meta["mark"] == mark
        np.testing.assert_allclose(meta["object_start"][:2], contract.evaluation_grid[mark][:2], atol=1e-3)


def test_a_check_only_run_compares_the_policy_with_the_real_configuration_and_never_connects(urdf_path, tmp_path):
    import dataclasses

    from sim2real_gen3_lite.guard_replay import robot_config
    from sim2real_gen3_lite.policy_runner import RunnerCliConfig, start

    cfg = dataclasses.replace(robot_config(CONFIGS / "t1_real_teacher.json"), urdf_path=urdf_path)

    def never_connected(robot_cfg):
        robot = object.__new__(Gen3LiteHil)  # no backend: any use of the arm fails
        robot.config = robot_cfg
        robot.connect = lambda *a, **k: pytest.fail("a check-only run connected to the arm")
        return robot

    settings = RunnerSettings(privileged="known_start", marks=[0, 3, 16, 19, 9], check_only=True)
    run_dir = tmp_path / "run"
    shipped = RunnerCliConfig(robot=cfg, policy_dir=str(CONFIGS / "policies" / "teacher_t1_run6"), runner=settings)
    assert start(shipped, run_dir, make_robot=never_connected) == [] and not run_dir.exists()

    slower = dataclasses.replace(cfg, control_period_s=0.2)  # not the arm the policy was trained for
    with pytest.raises(ContractMismatch, match="control_period_s"):
        start(dataclasses.replace(shipped, robot=slower), run_dir, make_robot=never_connected)
    assert not run_dir.exists()

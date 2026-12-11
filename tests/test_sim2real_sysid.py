"""System identification, rehearsed end to end on a fake arm with a known response:
the real ``Gen3LiteHil`` drives the recorder's plan, and the fit must recover the
controller mode and the response. No hardware."""

import json

import numpy as np
import pytest

from lerobot_robot_ros import Gen3LiteHil, Gen3LiteHilFakeConfig
from sim2real_gen3_lite.control_model import ActuatorConfig, TrajectoryConfig
from sim2real_gen3_lite.sysid.dynamic_backend import DynamicArmBackend
from sim2real_gen3_lite.sysid.fit import describe, fit
from sim2real_gen3_lite.sysid.record import excitation_plan, load, record, save

TOP_DOWN = [0.323, -0.356, 1.508, 1.571, 1.278, -0.201]


def test_plan_stays_within_reach_starts_upward_and_returns():
    plan = excitation_plan(reach_steps=5, random_steps=80)
    offset = np.cumsum(plan, axis=0)
    assert np.abs(plan).max() <= 1.0 and np.abs(offset).max() <= 5.0 + 1e-9
    assert offset[:, 2].min() >= -1e-9  # never below the start height
    np.testing.assert_allclose(offset[-1], 0.0, atol=1e-9)
    assert plan[0].tolist() == [0.0, 0.0, 1.0]


def make_recording(urdf_path, kinematics, tmp_path, trajectory, actuator, period=0.05, plan=None, record_kw=None,
                   backend_kw=None, after=None, **kw):
    """At 20 Hz with matching limits, to halve the test's wall time; the plan is the same."""
    cfg = Gen3LiteHilFakeConfig(urdf_path=urdf_path, calibration_dir=tmp_path, reset_joint_positions=TOP_DOWN,
                                control_period_s=period, max_obs_age_s=5.0, home_speed=30.0, **kw)
    cfg.action_time_from_start_sec = 2 * period
    record_kw = record_kw or {}
    backend = DynamicArmBackend(cfg, start_joints=TOP_DOWN, trajectory=TrajectoryConfig(2 * period, *trajectory),
                                actuator=actuator, noise_rad=2e-5, **(backend_kw or {}))
    robot = Gen3LiteHil(cfg, backend=backend, kinematics=kinematics)
    robot.connect()
    try:
        rec = record(robot, plan if plan is not None else excitation_plan(reach_steps=4, pause=5, random_steps=50),
                     note="rehearsal", settle_s=0.4, **record_kw)
        if after is not None:
            after(robot)
        return rec
    finally:
        robot.disconnect()


@pytest.mark.parametrize(
    "trajectory, delay, freq, zeta",
    [(("measured", "linear"), 0.03, 5.0, 0.8), (("desired", "linear"), 0.05, 3.0, 1.0)],
)
def test_fit_recovers_the_mode_and_response_of_a_known_arm(urdf_path, kinematics, tmp_path, trajectory, delay, freq, zeta):
    rec = make_recording(urdf_path, kinematics, tmp_path, trajectory, ActuatorConfig(delay, freq, zeta))
    save(tmp_path / "rec.npz", rec)
    rec = load(tmp_path / "rec.npz")
    assert rec["meta"]["note"] == "rehearsal" and len(rec["state_t"]) > 5 * len(rec["cmd_t"])
    assert rec["meta"]["counters"]["ik_rejections"] == 0

    result = fit([rec], urdf_path)
    print(describe(result))
    assert (result["mode"]["start"], result["mode"]["interpolation"]) == trajectory
    assert result["start_margin"] > 3.0  # where segments start is identified clearly
    assert result["passes_gate"] and result["held_out_tool_error"]["p95_m"] < 0.001
    pj = result["per_joint"]
    assert sum(pj["excited"]) >= 3
    # delay and bandwidth trade off against each other; their sum (the lag on a ramp) is what is identified
    np.testing.assert_allclose(pj["lag_s"], delay + 2 * zeta / (2 * np.pi * freq), atol=0.012)


def test_recording_measures_the_gripper_speed(urdf_path, kinematics, tmp_path):
    """The fake arm's gripper moves at 0.6 joint units per second. A teacher trained at
    one gripper speed failed at another (gate G6), so the real one has to be measured."""
    from sim2real_gen3_lite.sysid.fit import gripper_response

    rec = make_recording(urdf_path, kinematics, tmp_path, ("desired", "linear"), ActuatorConfig(0.03, 5.0, 0.8),
                         plan=excitation_plan(reach_steps=1, pause=1, random_steps=0), use_gripper=True,
                         record_kw={"gripper_cycles": 2, "gripper_hold_s": 1.8})
    grip = gripper_response(rec)
    assert grip["moves"] == 4
    np.testing.assert_allclose([grip["closing_speed"], grip["opening_speed"]], 0.6, rtol=0.05)
    assert 0.0 <= grip["delay_s"] < 0.03  # the fake gripper starts at once
    assert grip["closed_reading"] == pytest.approx(0.85, abs=0.01) and grip["reading_on_object"] is None
    no_gripper = dict(rec, cmd_gripper=np.full_like(rec["cmd_gripper"], np.nan))
    assert gripper_response(no_gripper) is None


def test_compose_plan_appends_gripper_cycles_and_checks_codes():
    from sim2real_gen3_lite.sysid.record import CLOSE, OPEN, STAY, compose_plan

    plan = compose_plan(np.array([[1.0, 0, 0], [-1.0, 0, 0]]), period_s=0.1, gripper_cycles=2, gripper_hold_s=3.0)
    assert plan.shape == (122, 4) and plan[:2, 3].tolist() == [STAY, STAY] and not plan[2:, :3].any()
    assert plan[2:, 3].tolist() == ([CLOSE] * 30 + [OPEN] * 30) * 2
    assert compose_plan(None, period_s=0.1).shape == (0, 4)
    assert compose_plan(np.array([[2.0, 0, 0, 0.0]]), period_s=0.1)[0].tolist() == [1.0, 0.0, 0.0, CLOSE]  # clipped to [-1, 1]
    with pytest.raises(ValueError):
        compose_plan(np.array([[0.0, 0, 0, 3.0]]), period_s=0.1)


def test_recording_on_an_object_reports_the_reading_it_stops_at(urdf_path, kinematics, tmp_path):
    """Gripper-only recording with a descent, on a lagging fake arm whose gripper cannot
    close past 0.46 (the cylinder between the fingers). The tool goes down by the
    distance asked, though the robot class shortens commands to a lagging arm; the
    gripper closes only at the bottom; the arm ends where it started; the reading on
    the object comes back."""
    from sim2real_gen3_lite.sysid.fit import gripper_moves, merged_gripper_response

    rec = make_recording(urdf_path, kinematics, tmp_path, ("measured", "linear"), ActuatorConfig(0.03, 5.0, 0.8),
                         plan=np.zeros((0, 3)), use_gripper=True, backend_kw={"gripper_stop": 0.46},
                         record_kw={"kind": "gripper_on_object", "descend_m": 0.06, "gripper_cycles": 2, "gripper_hold_s": 1.6})
    meta = json.loads(rec["meta"])
    assert meta["kind"] == "gripper_on_object" and meta["counters"]["box_clipped_commands"] == 0
    assert meta["descended_m"] == pytest.approx(0.06, abs=0.0005)
    assert meta["counters"]["lead_clipped_commands"] > 0  # commands were shortened, and more were sent to make up for it
    assert int((rec["action"][:, 2] < 0).sum()) > 12  # 12 full steps of 0.5 cm would have been 6 cm on an arm without lag
    moves = gripper_moves(rec)
    assert [m["closing"] for m in moves] == [True, False, True, False] and all(m["stalled"] for m in moves if m["closing"])
    grip = merged_gripper_response([rec])
    np.testing.assert_allclose(grip["reading_on_object_all"], 0.46, atol=0.005)
    assert grip["closed_reading"] is None and abs(grip["closing_speed"] - 0.6) < 0.05
    z = np.array([kinematics.fk(q)[0][2] for q in rec["state_q"][:: max(1, len(rec["state_q"]) // 200)]])
    assert z[0] - z.min() == pytest.approx(0.06, abs=0.003) and abs(z[-1] - z[0]) < 0.003
    closed_at = rec["cmd_t"][np.flatnonzero(np.diff(rec["cmd_gripper"]) > 0.5)[0] + 1]
    z_then = kinematics.fk(rec["state_q"][np.searchsorted(rec["state_t"], closed_at)])[0][2]
    assert z[0] - z_then == pytest.approx(0.06, abs=0.003)


def test_a_replay_recording_validates_the_fitted_model(urdf_path, kinematics, tmp_path):
    """A (K, 4) action sequence (as exported from a simulated teacher) driven through the
    recorder, then predicted by a model fitted on a separate excitation recording."""
    from sim2real_gen3_lite.sysid.fit import validate

    actuator = ActuatorConfig(0.03, 5.0, 0.8)
    save(tmp_path / "fit.npz", make_recording(urdf_path, kinematics, tmp_path, ("measured", "linear"), actuator))
    fitted = fit([load(tmp_path / "fit.npz")], urdf_path)
    rng = np.random.default_rng(1)
    replay = np.column_stack([np.clip(rng.normal(0, 0.6, size=(60, 3)), -1, 1), rng.choice([0.0, 1.0, 2.0], size=60)])
    replay[:, 2] = np.abs(replay[:, 2]) * np.where(np.arange(60) < 30, 1, -1)  # up, then back down
    rec = make_recording(urdf_path, kinematics, tmp_path, ("measured", "linear"), actuator, plan=replay,
                         use_gripper=True, record_kw={"kind": "replay"})
    save(tmp_path / "replay.npz", rec)
    report = validate(fitted, [load(tmp_path / "replay.npz")], urdf_path, names=["replay"])
    assert report[0]["kind"] == "replay" and report[0]["passes_gate"] and report[0]["p95_m"] < 0.002


def test_a_failing_joint_state_makes_the_recording_fail_loudly(urdf_path, kinematics, tmp_path):
    from sim2real_gen3_lite.sysid.record import StateSampler

    class Stalled:
        joint_state_age = 0.0

        def joint_positions(self):
            raise RuntimeError("Joint state is 1.20s old (limit 1.0s): driver down or /joint_states stalled.")

    with StateSampler(Stalled(), ["joint_1"], None) as sampler:
        import time

        time.sleep(0.05)
    assert sampler.errors and "stalled" in sampler.errors[0] and not sampler.t


def test_the_recorder_config_covers_the_task_and_the_replays_exist():
    """config/sim2real/t1_sysid.json: T1's reset pose and floor, 3 cm more headroom than
    T1's tool box so the excitation (5 cm up from the reset pose) is not clipped."""
    from pathlib import Path

    from lerobot.robots import RobotConfig

    from sim2real_gen3_lite import t1_task
    from sim2real_gen3_lite.sysid.record import compose_plan, load_plan_file

    root = Path(__file__).resolve().parents[1]
    block = json.loads((root / "config/sim2real/t1_sysid.json").read_text())["robot"]
    cfg = RobotConfig.get_choice_class(block.pop("type"))(**block)
    assert cfg.use_gripper and list(cfg.reset_joint_positions) == list(t1_task.TOP_DOWN)
    lo, hi = t1_task.TOOL_BOX
    assert list(cfg.ee_bounds_min) == list(lo) and list(cfg.ee_bounds_max[:2]) == list(hi[:2])
    assert cfg.ee_bounds_max[2] >= 0.20 + 0.05 + 0.01  # reset height, the plan's reach, a margin
    files = sorted((root / "config/sim2real/replay").glob("t1_teacher_*.npz"))
    assert len(files) == 5
    for f in files:
        plan = compose_plan(load_plan_file(f), cfg.control_period_s)
        assert plan.shape[1] == 4 and 30 <= len(plan) <= 150 and np.abs(plan[:, :3]).max() <= 1.0


def test_the_recorder_ends_at_the_reset_pose(urdf_path, kinematics, tmp_path):
    """The plan undoes the steps it commanded, and the robot class shortens some of them
    on a lagging arm, so the plan ends away from where it started (2 to 3 cm on the real
    arm, 9 Dec 2026: the table was nearly marked in the wrong place). The recorder then
    drives back to the reset pose; the recording itself does not include that move."""
    ends = {}

    def tool_from_reset(key):
        def measure(robot):
            obs = robot.get_observation()
            ends[key] = np.linalg.norm(np.array([obs["ee.x"], obs["ee.y"], obs["ee.z"]]) - kinematics.fk(TOP_DOWN)[0])
        return measure

    plan = excitation_plan(reach_steps=4, pause=2, random_steps=40)
    arm = (("measured", "linear"), ActuatorConfig(0.03, 5.0, 0.8))
    left = make_recording(urdf_path, kinematics, tmp_path, *arm, plan=plan, record_kw={"return_to_reset": False}, after=tool_from_reset("left"))
    back = make_recording(urdf_path, kinematics, tmp_path, *arm, plan=plan, after=tool_from_reset("back"))
    # Measured the moment the homing move reports done: within its joint tolerance, still settling.
    assert ends["left"] > 0.01 and ends["back"] < 0.005
    assert len(back["cmd_t"]) == len(left["cmd_t"])  # the return move is not part of the recording


def test_a_return_move_that_fails_does_not_lose_the_recording(urdf_path, kinematics, tmp_path, monkeypatch):
    """The recording is complete before the arm goes back. If the way back is blocked the
    data is still returned, and says the arm is not at the reset pose."""
    import sim2real_gen3_lite.sysid.record as recorder
    from sim2real_gen3_lite.route import RouteBlocked

    drive, calls = recorder.go_to_reset, []

    def blocked_on_the_way_back(robot, reset, via=None):
        calls.append(1)
        if len(calls) == 2:
            raise RouteBlocked("blocked on the way back")
        return drive(robot, reset, via)

    monkeypatch.setattr(recorder, "go_to_reset", blocked_on_the_way_back)
    rec = make_recording(urdf_path, kinematics, tmp_path, ("measured", "linear"), ActuatorConfig(0.03, 5.0, 0.8),
                         plan=excitation_plan(reach_steps=4, pause=2, random_steps=10))
    assert len(calls) == 2 and len(rec["cmd_t"]) > 10 and len(rec["state_t"]) > 100
    assert "RouteBlocked: blocked on the way back" in json.loads(rec["meta"])["return_to_reset_error"]
    monkeypatch.setattr(recorder, "go_to_reset", drive)
    clean = make_recording(urdf_path, kinematics, tmp_path, ("measured", "linear"), ActuatorConfig(0.03, 5.0, 0.8),
                           plan=excitation_plan(reach_steps=4, pause=2, random_steps=10))
    assert json.loads(clean["meta"])["return_to_reset_error"] == ""

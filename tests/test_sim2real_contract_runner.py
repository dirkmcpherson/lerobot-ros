"""The contract check and the policy runner, on the fake arm. No hardware."""

import csv
import json

import numpy as np
import pytest
import torch
from lerobot.cameras.opencv import OpenCVCameraConfig

from lerobot_robot_ros import FakeArmBackend, Gen3LiteHil, Gen3LiteHilFakeConfig
from sim2real_gen3_lite.contract import (
    CameraSpec,
    Contract,
    ContractMismatch,
    ObservationSpec,
    contract_for_robot,
    file_sha256,
    kinematics_signature,
    mismatches,
    preprocess_image,
    require_match,
)
from sim2real_gen3_lite.policy_runner import KnownStartObject, PolicyRunner, RunnerSettings, load_policy

from .conftest import START_JOINTS

PERIOD = 0.02
TOP_DOWN = [0.323, -0.356, 1.508, 1.571, 1.278, -0.201]


def config(urdf_path, tmp_path, **overrides):
    cams = {"front": OpenCVCameraConfig(index_or_path=0, fps=10, width=64, height=48)}
    kw = dict(urdf_path=urdf_path, calibration_dir=tmp_path, use_gripper=True, control_period_s=PERIOD,
              max_ee_speed_m_s=0.5, cameras=cams, max_obs_age_s=5.0, reset_joint_positions=START_JOINTS,
              home_speed=30.0)
    kw.update(overrides)
    return Gen3LiteHilFakeConfig(**kw)


def make(cfg, kinematics):
    robot = Gen3LiteHil(cfg, backend=FakeArmBackend(cfg, start_joints=START_JOINTS), kinematics=kinematics)
    robot.connect()
    return robot


class PushX(torch.nn.Module):
    """Moves +x at full speed, closes the gripper once the image and state look as agreed."""

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        state, image = obs["state"], obs["image.front"]
        assert state.shape[1] == 14 and image.dtype == torch.uint8 and image.shape[1] == 2
        out = torch.zeros(1, 4)
        out[0, 0] = 1.0
        out[0, 3] = 0.0 if float(state[0, 10]) > 0.5 else 1.0  # previous applied x
        return out


def export(tmp_path, cfg, urdf_path, **fields):
    cam = CameraSpec(height=48, width=64, crop=[8, 16, 32, 32], resize=[16, 16])
    contract = contract_for_robot(cfg, urdf_path, observation=ObservationSpec(cameras={"front": cam}, image_history=2),
                                  episode_s=10 * PERIOD, **fields)
    out = tmp_path / "export"
    out.mkdir(exist_ok=True)
    torch.jit.script(PushX()).save(str(out / "policy.pt"))
    contract.policy_sha256 = file_sha256(out / "policy.pt")
    contract.save(out / "contract.json")
    return out


# ----------------------------------------------------------------------- contract


def test_contract_round_trips_and_detects_edits(urdf_path, tmp_path):
    out = export(tmp_path, config(urdf_path, tmp_path), urdf_path)
    contract = Contract.load(out / "contract.json")
    assert contract.state_dim == 14 and contract.action_keys[-1] == "gripper"
    body = json.loads((out / "contract.json").read_text())
    body["command_path"]["limits"]["max_speed_m_s"] = 0.3  # a hand edit
    (out / "contract.json").write_text(json.dumps(body))
    with pytest.raises(ContractMismatch, match="hash"):
        Contract.load(out / "contract.json")


def test_matching_robot_passes_and_every_difference_is_named(urdf_path, tmp_path):
    cfg = config(urdf_path, tmp_path)
    out = export(tmp_path, cfg, urdf_path)
    contract = Contract.load(out / "contract.json")
    keys = contract.observation.state_keys
    require_match(contract, cfg, urdf_path, keys, out / "policy.pt")

    changed = config(urdf_path, tmp_path, ee_bounds_max=[0.43, 0.29, 0.30], max_ee_lead_m=0.02, use_gripper=False,
                     reset_joint_positions=TOP_DOWN,
                     cameras={"front": OpenCVCameraConfig(index_or_path=0, fps=10, width=128, height=128)})
    problems = "\n".join(mismatches(contract, changed, urdf_path, keys[::-1]))
    for expected in ("limits.box_max.2", "limits.max_lead_m", "use_gripper", "reset_joint_positions", "state_keys",
                     "action_keys", "camera 'front'"):
        assert expected in problems, f"{expected} not reported in:\n{problems}"

    (out / "policy.pt").write_bytes(b"not the policy")
    with pytest.raises(ContractMismatch, match="sha256"):
        require_match(contract, cfg, urdf_path, keys, out / "policy.pt")


def test_kinematics_signature_ignores_formatting_but_not_geometry(urdf_path, tmp_path):
    arm = [f"joint_{i}" for i in range(1, 7)]
    text = open(urdf_path).read()
    same = tmp_path / "same.urdf"
    same.write_text(text.replace("package://kortex_description/", "/somewhere/else/"))
    moved = tmp_path / "moved.urdf"
    moved.write_text(text.replace('xyz="0 0 0.130"', 'xyz="0 0 0.131"'))
    assert kinematics_signature(str(same), arm, "tool_frame") == kinematics_signature(urdf_path, arm, "tool_frame")
    assert kinematics_signature(str(moved), arm, "tool_frame") != kinematics_signature(urdf_path, arm, "tool_frame")


def test_preprocess_crops_resizes_and_refuses_float_images():
    spec = CameraSpec(height=48, width=64, crop=[8, 16, 32, 32], resize=[16, 16])
    frame = torch.zeros(48, 64, 3, dtype=torch.uint8)
    frame[8:40, 16:48] = 200
    out = preprocess_image(frame, spec)
    assert out.shape == (16, 16, 3) and out.dtype == torch.uint8 and int(out.min()) == 200
    with pytest.raises(ContractMismatch, match="uint8"):
        preprocess_image(frame.float() / 255, spec)
    with pytest.raises(ContractMismatch, match="contract says"):
        preprocess_image(torch.zeros(64, 64, 3, dtype=torch.uint8), spec)


# ----------------------------------------------------------------------- runner


def test_runner_drives_the_robot_class_and_logs_every_step(urdf_path, kinematics, tmp_path):
    cfg = config(urdf_path, tmp_path)
    out = export(tmp_path, cfg, urdf_path)
    contract, policy, path = load_policy(out)
    robot = make(cfg, kinematics)
    try:
        require_match(contract, cfg, urdf_path, robot.state_keys, path)
        x0 = kinematics.fk(robot.backend.joints)[0]
        runner = PolicyRunner(robot, contract, policy, tmp_path / "run",
                              RunnerSettings(episodes=2, success="none", reset_wait_s=0.0))
        results = runner.run()
        runner.close()
    finally:
        robot.disconnect()
    assert [r.steps for r in results] == [10, 10] and not any(r.aborted for r in results)
    rows = list(csv.DictReader(open(tmp_path / "run" / "steps.csv")))
    assert len(rows) == 20
    first = rows[:10]
    np.testing.assert_allclose([float(r["applied.x"]) for r in first], 1.0, atol=1e-6)
    assert [float(r["action.gripper"]) for r in first] == [1.0] + [0.0] * 9  # closes once it has moved
    moved = float(first[-1]["obs.ee.x"]) - x0[0]
    assert moved == pytest.approx(0.09, abs=1e-3)  # nine commands seen in the last observation
    periods = [float(r["period_s"]) for r in first[1:]]
    assert min(periods) >= PERIOD and max(periods) < PERIOD + 0.01  # never early, and on time
    assert len(list(csv.DictReader(open(tmp_path / "run" / "episodes.csv")))) == 2


def test_runner_stops_the_episode_and_holds_when_the_policy_misbehaves(urdf_path, kinematics, tmp_path):
    cfg = config(urdf_path, tmp_path)
    contract = Contract.load(export(tmp_path, cfg, urdf_path) / "contract.json")
    robot = make(cfg, kinematics)
    try:
        bad = lambda obs: torch.tensor([[float("nan"), 0.0, 0.0, 1.0]])  # noqa: E731
        runner = PolicyRunner(robot, contract, bad, tmp_path / "run", RunnerSettings(episodes=3, success="none", reset_wait_s=0.0))
        results = runner.run()
        runner.close()
        sent = len(robot.backend.sent)
    finally:
        robot.disconnect()
    assert len(results) == 1 and "non-finite" in results[0].aborted
    assert sent > 0 and robot.ik_rejections == 0


def test_operator_scores_success_and_places_the_object(urdf_path, kinematics, tmp_path):
    cfg = config(urdf_path, tmp_path)
    contract = Contract.load(export(tmp_path, cfg, urdf_path, evaluation_grid=[[0.3, 0.1, 0.05], [0.32, 0.12, 0.05]]) / "contract.json")
    robot = make(cfg, kinematics)
    asked = []
    try:
        zero = lambda obs: torch.tensor([[0.0, 0.0, 0.0, 1.0]])  # noqa: E731
        runner = PolicyRunner(robot, contract, zero, tmp_path / "run",
                              RunnerSettings(episodes=2, success="operator", prompt_object_placement=True, reset_wait_s=0.0),
                              ask=lambda q: (asked.append(q), "y" if "success" in q and "0" in q.split(":")[0] else "n")[1])
        results = runner.run()
        runner.close()
    finally:
        robot.disconnect()
    assert [r.success for r in results] == [True, False]
    assert sum("place the object" in q for q in asked) == 2 and "x 0.320" in asked[2]


def test_known_start_object_follows_the_tool_only_after_a_stalled_grasp():
    obj = KnownStartObject([0.30, 0.10, 0.05], gripper_open=0.0, gripper_close=0.85)
    above = np.array([0.30, 0.10, 0.12])
    for g in (0.0, 0.0):  # open, hovering: the object stays on its mark
        np.testing.assert_allclose(obj.update(above, g, 1.0), [0.30, 0.10, 0.05])
    at = np.array([0.30, 0.105, 0.06])
    for g in (0.1, 0.25, 0.4, 0.48, 0.48, 0.48, 0.48, 0.48):  # closing, then stalled on the object
        obj.update(at, g, 0.0)
    lifted = obj.update(at + [0.0, 0.0, 0.10], 0.48, 1.0)
    np.testing.assert_allclose(lifted, [0.30, 0.10, 0.15])
    released = obj.update(at + [0.0, 0.1, 0.10], 0.3, 2.0)  # opening: it stays where it was
    np.testing.assert_allclose(released, lifted)
    # a close that runs to the end stop caught nothing
    miss = KnownStartObject([0.30, 0.10, 0.05], 0.0, 0.85)
    for g in (0.2, 0.5, 0.8, 0.85, 0.85, 0.85, 0.85, 0.85):
        miss.update(at, g, 0.0)
    np.testing.assert_allclose(miss.update(at + [0.0, 0.0, 0.1], 0.85, 1.0), [0.30, 0.10, 0.05])


# ----------------------------------------------------------------------- task T1


def t1_contract(urdf_path):
    from sim2real_gen3_lite import t1_task
    from sim2real_gen3_lite.contract import command_path_dict

    command = t1_task.command_config(urdf_path)
    return Contract(command_path=command_path_dict(command), control_period_s=t1_task.CONTROL_PERIOD,
                    kinematics_signature=kinematics_signature(urdf_path, command.joint_names, command.ee_link))


@pytest.mark.parametrize(
    "name, accept",
    [("t1_fake.json", ["command_path.guard.enabled"]), ("t1_real_teacher.json", []), ("t1_genesis.json", [])],
)
def test_shipped_robot_configs_equal_the_task_the_policy_is_trained_on(urdf_path, name, accept):
    """config/sim2real/*.json against sim2real_gen3_lite/t1_task.py, which the training scene is built from."""
    import json
    from pathlib import Path

    from lerobot.robots import RobotConfig

    body = json.loads((Path(__file__).parents[1] / "config" / "sim2real" / name).read_text())
    robot = dict(body["robot"])
    cfg = RobotConfig.get_choice_class(robot.pop("type"))(**robot)
    contract = t1_contract(urdf_path)
    assert require_match(contract, cfg, urdf_path, accept=accept) == [
        p for p in mismatches(contract, cfg, urdf_path) if p.split(":")[0] in accept
    ]
    assert body["runner"].get("accept_mismatch", []) == accept


def test_accepting_a_difference_is_by_name_and_anything_else_still_stops(urdf_path, tmp_path):
    contract = t1_contract(urdf_path)
    cfg = config(urdf_path, tmp_path, cameras={}, control_period_s=0.1, max_ee_speed_m_s=0.1, reset_joint_positions=TOP_DOWN,
                 ee_bounds_min=[0.24, 0.04, 0.05], ee_bounds_max=[0.40, 0.28, 0.24])
    with pytest.raises(ContractMismatch, match="guard.enabled"):
        require_match(contract, cfg, urdf_path)
    assert len(require_match(contract, cfg, urdf_path, accept=["command_path.guard.enabled"])) == 1
    cfg.ee_bounds_max = [0.40, 0.28, 0.30]
    with pytest.raises(ContractMismatch, match="box_max"):
        require_match(contract, cfg, urdf_path, accept=["command_path.guard.enabled"])
    with pytest.raises(ContractMismatch, match="do not exist"):
        require_match(t1_contract(urdf_path), config(urdf_path, tmp_path, cameras={}, control_period_s=0.1, max_ee_speed_m_s=0.1,
                      reset_joint_positions=TOP_DOWN, ee_bounds_min=[0.24, 0.04, 0.05], ee_bounds_max=[0.40, 0.28, 0.24]),
                      urdf_path, accept=["command_path.guard.enabled", "command_path.limits.max_lead_m"])

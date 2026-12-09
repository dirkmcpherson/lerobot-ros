"""The torch control model against the originals it copies: pinocchio kinematics,
``ee_delta.limit_step`` and, on whole command sequences, ``Gen3LiteHil.send_action``.

No hardware. float64 throughout so differences are numerical noise, not precision.
"""

import types

import numpy as np
import pytest
import torch

from lerobot_robot_ros import FakeArmBackend, Gen3LiteHil, Gen3LiteHilFakeConfig, gen3_lite_hil
from lerobot_robot_ros.ee_delta import EeLimits
from lerobot_robot_ros.ee_delta import limit_step as limit_step_np
from sim2real_gen3_lite.control_model import (
    ActuatorConfig,
    ActuatorModel,
    ArmSim,
    ArmSimConfig,
    ChainKinematics,
    CommandPath,
    EeLimitValues,
    TrajectoryConfig,
    TrajectoryController,
    from_robot_config,
    limit_step,
    log3,
)

from .conftest import START_JOINTS

ARM = [f"joint_{i}" for i in range(1, 7)]
TOP_DOWN = [0.323, -0.356, 1.508, 1.571, 1.278, -0.201]  # tool at (0.30, 0.15, 0.20), pointing down
GENESIS_BOX = ([0.24, 0.04, 0.05], [0.40, 0.28, 0.24])
F64 = torch.float64


@pytest.fixture(scope="module")
def chain(urdf_path):
    return ChainKinematics(urdf_path, ARM, "tool_frame", dtype=F64)


# ----------------------------------------------------------------------- kinematics


def test_fk_matches_pinocchio(chain, kinematics):
    rng = np.random.default_rng(0)
    q = rng.uniform(-2.5, 2.5, size=(200, 6))
    pos, rot = chain.fk(torch.tensor(q))
    for i in range(len(q)):
        p, r = kinematics.fk(q[i])
        np.testing.assert_allclose(pos[i].numpy(), p, atol=1e-12)
        np.testing.assert_allclose(rot[i].numpy(), r, atol=1e-12)


def test_jacobian_matches_pinocchio(chain, kinematics):
    pin = kinematics._pin
    rng = np.random.default_rng(1)
    q = rng.uniform(-2.5, 2.5, size=(50, 6))
    _, _, jac = chain.jacobian(torch.tensor(q))
    for i in range(len(q)):
        pin.computeJointJacobians(kinematics.model, kinematics.data, kinematics._q(q[i]))
        pin.updateFramePlacements(kinematics.model, kinematics.data)
        ref = pin.getFrameJacobian(kinematics.model, kinematics.data, kinematics._frame, pin.LOCAL_WORLD_ALIGNED)
        np.testing.assert_allclose(jac[i].numpy(), ref, atol=1e-12)


def test_log3_matches_pinocchio_including_small_and_near_pi(kinematics):
    pin = kinematics._pin
    rng = np.random.default_rng(2)
    vecs = [rng.normal(size=3) * s for s in (1e-9, 1e-6, 1e-3, 0.1, 1.0, 2.5) for _ in range(20)]
    vecs += [v / np.linalg.norm(v) * (np.pi - 1e-7) for v in rng.normal(size=(20, 3))]
    mats = np.stack([pin.exp3(v) for v in vecs])
    out = log3(torch.tensor(mats)).numpy()
    for v, o, m in zip(vecs, out, mats, strict=True):
        ref = pin.log3(m)
        # near pi the vector's sign is arbitrary: compare the rotations they generate
        np.testing.assert_allclose(pin.exp3(o), pin.exp3(ref), atol=1e-6)
        if np.linalg.norm(v) < 3.0:
            np.testing.assert_allclose(o, ref, atol=1e-9)


def test_log3_keeps_small_angles_in_float32():
    angle = torch.tensor([1e-4, 3e-4, 1e-3], dtype=torch.float32)
    c, s, z, o = torch.cos(angle), torch.sin(angle), torch.zeros(3), torch.ones(3)
    rot = torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)
    np.testing.assert_allclose(log3(rot)[:, 2].numpy(), angle.numpy(), rtol=2e-3)


def test_ik_matches_pinocchio_step_for_step(chain, kinematics):
    """Reachable steps, unreachable ones, and limits that bind, in one batch."""
    rng = np.random.default_rng(3)
    lo, hi = [-2.68, -2.61, -2.61, -2.6, -2.53, -2.6], [2.68, 2.61, 2.61, 2.6, 2.53, 2.6]
    seeds, targets, rots = [], [], []
    for base in (START_JOINTS, TOP_DOWN):
        for _ in range(60):
            seed = np.array(base) + rng.normal(scale=0.05, size=6)
            p, r = kinematics.fk(seed)
            scale = rng.choice([0.005, 0.01, 0.03, 0.3])  # the last is far out of one step's reach
            seeds.append(seed)
            targets.append(p + rng.normal(size=3) * scale)
            rots.append(r)
    q, pe, re = chain.ik(torch.tensor(np.array(seeds)), torch.tensor(np.array(targets)), torch.tensor(np.array(rots)),
                         lower=torch.tensor(lo, dtype=F64), upper=torch.tensor(hi, dtype=F64))
    for i in range(len(seeds)):
        q_ref, pe_ref, re_ref = kinematics.ik(seeds[i], targets[i], rots[i], lower=lo, upper=hi)
        np.testing.assert_allclose(q[i].numpy(), q_ref, atol=1e-8)
        assert float(pe[i]) == pytest.approx(pe_ref, abs=1e-9)
        assert float(re[i]) == pytest.approx(re_ref, abs=1e-9)


# ----------------------------------------------------------------------- limit_step


def test_limit_step_matches_the_original_on_fuzzed_inputs():
    rng = np.random.default_rng(4)
    lim_np = EeLimits()
    lim = EeLimitValues()
    n = 4000
    action = rng.normal(scale=1.2, size=(n, 3))
    action[rng.random(n) < 0.2] = rng.choice([-1.0, 0.0, 1.0], size=(int((rng.random(n) < 0.2).sum()) or 1, 3))[0]
    measured = rng.uniform([0.10, 0.0, 0.0], [0.48, 0.33, 0.45], size=(n, 3))
    reference = measured + rng.normal(scale=0.02, size=(n, 3))
    dt = rng.uniform(0.0, 0.15, size=n)
    dt[rng.random(n) < 0.2] = np.nan
    target, flags = limit_step(torch.tensor(action), torch.tensor(reference), torch.tensor(measured), lim, torch.tensor(dt))
    hits = np.zeros(4, int)
    for i in range(n):
        t_ref, rep = limit_step_np(action[i], reference[i], measured[i], lim_np, None if np.isnan(dt[i]) else dt[i])
        np.testing.assert_allclose(target[i].numpy(), t_ref, atol=1e-12)
        got = [bool(flags.action_clipped[i]), bool(flags.step_clipped[i]), bool(flags.lead_clipped[i]), bool(flags.box_clipped[i])]
        want = [rep.action_clipped, rep.step_clipped, rep.lead_clipped, rep.box_clipped]
        assert got == want
        hits += np.array(want)
    assert all(hits > 50), hits  # every limit was exercised


def test_limit_step_rejects_non_finite_actions():
    z = torch.zeros(2, 3, dtype=F64)
    with pytest.raises(ValueError):
        limit_step(torch.tensor([[0.0, float("nan"), 0.0], [0.0, 0.0, 0.0]], dtype=F64), z, z, EeLimitValues())


# ----------------------------------------------------------------------- send_action, whole sequences


class LaggingBackend(FakeArmBackend):
    """A fake arm that moves only part of the way to each command, so the lead limit and
    the per-joint cap bind as they do on an arm that lags."""

    alpha = 0.35

    def send_action(self, action):
        self.sent.append({k: float(v) for k, v in action.items()})
        cmd = np.array([float(action[f"{j}.pos"]) for j in self._arm])
        self.joints = self.joints + self.alpha * (cmd - self.joints)
        if "gripper.pos" in action:
            self.gripper = self.gripper + 0.3 * (float(action["gripper.pos"]) - self.gripper)
        return action


class ProxyGuard:
    """The sphere proxy's default (one point at the tool frame) written as a guard object,
    to compare the block / hold / reference-restart logic like for like."""

    def __init__(self, kin, plane_z, margin, lo, hi):
        self.kin, self.plane_z, self.margin, self.lo, self.hi = kin, plane_z, margin, np.array(lo), np.array(hi)

    def assess(self, arm, gripper=0.0):
        p, _ = self.kin.fk(arm)
        v = max(self.margin - (p[2] - self.plane_z), 0.0)
        v += float(np.maximum(self.lo - p, 0).sum() + np.maximum(p - self.hi, 0).sum())
        return v, "proxy"


def run_both(urdf_path, kinematics, tmp_path, monkeypatch, *, start, steps, seed, guard=False, lag=0.35, **overrides):
    """Drive the real class and the torch model with the same actions and the same
    measured joints; return what each sent, step by step."""
    clock = types.SimpleNamespace(t=1000.0)
    monkeypatch.setattr(gen3_lite_hil, "time", types.SimpleNamespace(monotonic=lambda: clock.t))
    cfg = Gen3LiteHilFakeConfig(urdf_path=urdf_path, calibration_dir=tmp_path, watchdog_periods=1e9, use_gripper=True,
                                max_obs_age_s=60.0, **overrides)
    backend = LaggingBackend(cfg, start_joints=start)
    backend.alpha = lag
    robot = Gen3LiteHil(cfg, backend=backend, kinematics=kinematics)
    robot.connect()
    path_cfg = from_robot_config(cfg, urdf_path)
    if guard:
        robot._guard = ProxyGuard(kinematics, cfg.plane_z, cfg.plane_margin, cfg.workspace_min, cfg.workspace_max)
        path_cfg.guard.enabled = True
    path = CommandPath(path_cfg, 1, dtype=F64)

    rng = np.random.default_rng(seed)
    rows, drift = [], rng.normal(size=3)
    try:
        for k in range(steps):
            if k % 25 == 0:
                drift = rng.normal(size=3) * rng.choice([0.5, 1.0, 1.5])  # runs that reach the box walls
            action = np.clip(drift + rng.normal(scale=0.4, size=3), -1.6, 1.6)
            if rng.random() < 0.15:
                action = rng.choice([-1.0, 0.0, 1.0], size=3)
            grip = float(rng.choice([0, 1, 1, 1, 2]))
            dt = float(rng.choice([0.1, 0.1, 0.1, rng.uniform(0.02, 0.12), 0.8]))
            clock.t += dt
            arm, gmeas = backend.joints.copy(), backend.gripper
            before = dict(robot.counters())
            applied = robot.send_action({"delta_x": action[0], "delta_y": action[1], "delta_z": action[2], "gripper": grip})
            sent = backend.sent[-1]
            after = robot.counters()
            out = path.step(torch.tensor(action).view(1, 3), torch.tensor([grip], dtype=F64), torch.tensor(arm).view(1, 6),
                            torch.tensor([gmeas], dtype=F64), dt)
            rows.append({
                "sent": np.array([sent[f"{j}.pos"] for j in ARM]), "model": out.joint_command[0].numpy(),
                "sent_grip": sent["gripper.pos"], "model_grip": float(out.gripper_command[0]),
                "applied": np.array([applied[k] for k in ("delta_x", "delta_y", "delta_z")]),
                "model_applied": out.applied_action[0].numpy(),
                "counts": {k: after[k] - before[k] for k in after},
                "model_counts": {
                    "ik_rejections": int(out.ik_rejected[0]), "joint_capped_commands": int(out.joint_capped[0]),
                    "guard_blocks": int(out.guard_blocked[0]), "lead_clipped_commands": int(out.limit.lead_clipped[0]),
                    "box_clipped_commands": int(out.limit.box_clipped[0]),
                },
            })
    finally:
        robot.disconnect()
    return rows


def check(rows, need):
    totals = {k: 0 for k in rows[0]["model_counts"]}
    for i, r in enumerate(rows):
        np.testing.assert_allclose(r["model"], r["sent"], atol=1e-7, err_msg=f"joint command, step {i}")
        assert r["model_grip"] == pytest.approx(r["sent_grip"], abs=1e-12), f"gripper, step {i}"
        np.testing.assert_allclose(r["model_applied"], r["applied"], atol=1e-6, err_msg=f"applied action, step {i}")
        for k, v in r["model_counts"].items():
            assert v == r["counts"][k], f"{k} at step {i}"
            totals[k] += v
    for k in need:
        assert totals[k] > 0, f"the sequence never exercised {k}: {totals}"
    return totals


def test_sequences_match_from_the_home_orientation(urdf_path, kinematics, tmp_path, monkeypatch):
    rows = run_both(urdf_path, kinematics, tmp_path, monkeypatch, start=START_JOINTS, steps=400, seed=10, lag=0.2)
    check(rows, ["joint_capped_commands", "lead_clipped_commands", "box_clipped_commands"])


def test_sequences_match_top_down_in_the_genesis_task_box(urdf_path, kinematics, tmp_path, monkeypatch):
    """Frozen top-down orientation in the box the Genesis task uses."""
    rows = run_both(urdf_path, kinematics, tmp_path, monkeypatch, start=TOP_DOWN, steps=600, seed=11, lag=0.2,
                    reset_joint_positions=TOP_DOWN, ee_bounds_min=GENESIS_BOX[0], ee_bounds_max=GENESIS_BOX[1])
    check(rows, ["joint_capped_commands", "lead_clipped_commands", "box_clipped_commands"])


def test_sequences_match_through_ik_rejections(urdf_path, kinematics, tmp_path, monkeypatch):
    """A box that reaches where the arm cannot follow with the held orientation: rejected
    steps hold, and the reference stays where it was."""
    rows = run_both(urdf_path, kinematics, tmp_path, monkeypatch, start=START_JOINTS, steps=400, seed=14,
                    ee_bounds_min=[0.20, 0.08, 0.10], ee_bounds_max=[0.40, 0.24, 0.35])
    check(rows, ["ik_rejections", "joint_capped_commands"])


def test_sequences_match_when_the_arm_starts_away_from_the_frozen_orientation(urdf_path, kinematics, tmp_path, monkeypatch):
    """More than max_orientation_offset_rad from the frozen orientation: hold what the tool has."""
    rows = run_both(urdf_path, kinematics, tmp_path, monkeypatch, start=START_JOINTS, steps=150, seed=12,
                    reset_joint_positions=TOP_DOWN)
    check(rows, ["joint_capped_commands"])


def test_sequences_match_with_a_fast_arm(urdf_path, kinematics, tmp_path, monkeypatch):
    rows = run_both(urdf_path, kinematics, tmp_path, monkeypatch, start=TOP_DOWN, steps=200, seed=13, lag=1.0,
                    reset_joint_positions=TOP_DOWN)
    check(rows, ["box_clipped_commands"])


def test_guard_blocks_hold_and_restart_the_reference_alike(urdf_path, kinematics, tmp_path, monkeypatch):
    """A guard box smaller than the tool box, so the guard (not limit_step) stops the arm."""
    rows = run_both(urdf_path, kinematics, tmp_path, monkeypatch, start=START_JOINTS, steps=400, seed=14, guard=True,
                    workspace_min=[0.13, 0.01, 0.02], workspace_max=[0.45, 0.31, 0.50],
                    ee_bounds_min=[0.20, 0.08, 0.10], ee_bounds_max=[0.40, 0.24, 0.35], plane_z=0.205, plane_margin=0.005)
    check(rows, ["guard_blocks", "joint_capped_commands"])


def test_reset_restarts_from_the_measured_pose(urdf_path):
    cfg = Gen3LiteHilFakeConfig(urdf_path=urdf_path, use_gripper=True)
    path = CommandPath(from_robot_config(cfg, urdf_path), 3, dtype=F64)
    q = torch.tensor([START_JOINTS] * 3, dtype=F64)
    g = torch.zeros(3, dtype=F64)
    one = torch.tensor([[1.0, 0.0, 0.0]] * 3, dtype=F64)
    assert bool(path.step(one, None, q, g).resynced.all())
    assert not bool(path.step(one, None, q, g).resynced.any())
    path.reset(torch.tensor([1]))
    assert path.step(one, None, q, g).resynced.tolist() == [False, True, False]


def test_gripper_toggle_counts_one_per_change_of_request(urdf_path):
    cfg = Gen3LiteHilFakeConfig(urdf_path=urdf_path, use_gripper=True)
    path = CommandPath(from_robot_config(cfg, urdf_path), 1, dtype=F64)
    q, g, zero = torch.tensor([START_JOINTS], dtype=F64), torch.zeros(1, dtype=F64), torch.zeros(1, 3, dtype=F64)
    toggles = [bool(path.step(zero, torch.tensor([a], dtype=F64), q, g).gripper_toggled[0]) for a in (1, 0, 0, 0, 1, 2, 2, 0)]
    assert toggles == [False, True, False, False, False, True, False, True]


# ----------------------------------------------------------------------- trajectory and actuator


def test_trajectory_linear_from_desired_matches_the_genesis_backend():
    from lerobot_robot_ros.genesis_backend import interpolate

    tc = TrajectoryController(TrajectoryConfig(0.2, "desired", "linear"), 1, 2, dtype=F64)
    tc.reset(torch.zeros(1, 2, dtype=F64))
    start, goal, t0, now = np.zeros(2), np.zeros(2), 0.0, 0.0
    rng = np.random.default_rng(5)
    for _ in range(20):
        new_goal = rng.normal(size=2)
        start, goal, t0 = interpolate(start, goal, t0, 0.2, now), new_goal, now  # GenesisArmBackend.send_action
        tc.set_goal(torch.tensor(new_goal).view(1, 2), torch.zeros(1, 2, dtype=F64))
        for _ in range(10):  # 0.1 s of 10 ms steps: preempted halfway
            now += 0.01
            des, _ = tc.advance(0.01)
            np.testing.assert_allclose(des[0].numpy(), interpolate(start, goal, t0, 0.2, now), atol=1e-12)


def test_trajectory_from_measured_restarts_at_the_measured_state():
    tc = TrajectoryController(TrajectoryConfig(0.2, "measured", "cubic"), 1, 1, dtype=F64)
    tc.reset(torch.zeros(1, 1, dtype=F64))
    tc.set_goal(torch.ones(1, 1, dtype=F64), torch.full((1, 1), 0.25, dtype=F64))
    q0, _ = tc.advance(1e-9)
    assert float(q0) == pytest.approx(0.25, abs=1e-6)
    for _ in range(20):
        q, v = tc.advance(0.01)
    assert float(q) == pytest.approx(1.0) and float(v) == pytest.approx(0.0, abs=1e-9)


def test_actuator_delay_and_step_response():
    dt = 0.001
    act = ActuatorModel(ActuatorConfig(delay_s=0.0255, natural_freq_hz=6.0, damping_ratio=1.0), 1, 1, dt, dtype=F64)
    act.reset(torch.zeros(1, 1, dtype=F64))
    u = torch.ones(1, 1, dtype=F64)
    trace = [float(act.step(u)[0]) for _ in range(600)]
    assert max(trace[:25]) == 0.0  # nothing before the delay
    w = 2 * np.pi * 6.0
    t = np.arange(1, 601) * dt - 0.0255
    ideal = np.where(t > 0, 1 - (1 + w * t) * np.exp(-w * np.clip(t, 0, None)), 0.0)  # critically damped step
    assert np.abs(np.array(trace) - ideal).max() < 0.02
    assert trace[-1] == pytest.approx(1.0, abs=1e-3)


def test_arm_sim_tracks_a_straight_line_and_lags_while_moving(urdf_path):
    cfg = Gen3LiteHilFakeConfig(urdf_path=urdf_path, reset_joint_positions=TOP_DOWN,
                                ee_bounds_min=GENESIS_BOX[0], ee_bounds_max=GENESIS_BOX[1])
    sim = ArmSim(ArmSimConfig(command=from_robot_config(cfg, urdf_path)), 2, dtype=F64)
    sim.reset(torch.tensor([TOP_DOWN] * 2, dtype=F64))
    start = sim.tool_position().clone()
    act = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=F64)
    lags = []
    for _ in range(8):
        out = sim.step(act)
        lags.append(torch.linalg.norm(out.target_pos - sim.tool_position(), dim=-1))
    assert float(torch.stack(lags).max()) > 0.003  # it lags while moving
    for _ in range(10):
        out = sim.step(torch.zeros(2, 3, dtype=F64))
    moved = sim.tool_position() - start
    np.testing.assert_allclose(moved.numpy(), [[0.08, 0.0, 0.0], [0.0, 0.0, -0.08]], atol=2e-3)
    assert float(torch.linalg.norm(out.target_pos - sim.tool_position(), dim=-1).max()) < 1e-3  # and settles

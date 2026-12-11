"""The scene's robot against recordings of the real one (9 Dec 2026, streaming controller
yaml). CPU only. Needs the restock model and the recordings in ``recordings/``."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab_gen3_lite import assets
from sim2real_gen3_lite import t1_task
from sim2real_gen3_lite.sysid.recording import load

RECORDINGS = Path(__file__).resolve().parents[2] / "recordings"


def _available() -> bool:
    try:
        assets.restock_xml()
    except FileNotFoundError:
        return False
    return (RECORDINGS / "replay_streaming_0.npz").is_file()


pytestmark = pytest.mark.skipif(not _available(), reason="needs the restock model and recordings/")


def test_the_scene_arm_follows_the_real_arm_on_teacher_replays():
    """Gate G3 on the simulator that trains: 5 mm at the 95th percentile. Calibrated,
    the scene's arm is within 2.5 mm of the real one on motions it was not fitted to;
    the restock model as shipped (50 ms of lag on every joint) is about twice as far."""
    from mjlab_gen3_lite.real2sim import GATE_TOOL_ERROR_M, Robot, arm_error

    recs = [load(RECORDINGS / f"replay_streaming_{i}.npz") for i in (0, 3)]
    rows = arm_error(Robot(), recs)
    assert all(r["passes_gate"] and r["p95_m"] < 0.003 for r in rows) and GATE_TOOL_ERROR_M == 0.005
    shipped = arm_error(Robot(arm_damping_scale=(1.0,) * 6), recs[:1])[0]
    assert shipped["p95_m"] > 1.5 * rows[0]["p95_m"]
    np.testing.assert_allclose(Robot().lag_s() * 1000, [31.5, 20.5, 26.5, 22.0, 20.5, 22.0], atol=0.3)


def test_the_fit_finds_the_damping_a_recording_was_made_with():
    from mjlab_gen3_lite.real2sim import EXCITED_RAD, Robot, fit_arm_damping, replay_arm

    truth = np.array([0.5, 0.7, 0.4, 0.6, 0.8, 0.5])
    rec = load(RECORDINGS / "replay_streaming_0.npz")
    grid, sim, _ = replay_arm(Robot(arm_damping_scale=truth), rec)
    made = {**rec, "state_t": grid, "state_q": sim}  # the scene's own arm, with known damping, as "the real arm"
    fitted = fit_arm_damping([made])
    excited = np.ptp(rec["cmd_q"], axis=0) > EXCITED_RAD
    assert excited.sum() >= 4
    np.testing.assert_allclose(fitted[excited], truth[excited], rtol=0.06)


def test_the_scene_gripper_moves_and_reads_like_the_real_one():
    from mjlab_gen3_lite.real2sim import Robot, gripper_error, gripper_speed

    robot = Robot()
    assert gripper_speed(robot) == pytest.approx(1.52, rel=0.05)  # measured; 0.40 in the restock model as shipped
    assert gripper_speed(Robot(finger_damping_scale=1.0)) == pytest.approx(0.40, rel=0.1)
    error = gripper_error(robot, [load(RECORDINGS / "gripper_empty_a.npz")])[0]
    assert error["rms"] < 0.03 and error["max"] < 0.08
    # The reading at the ends of the travel: open reads below zero, closed on nothing stops at 0.83.
    assert assets.gripper_reading(0.0) == pytest.approx(-assets.GRIPPER_OPEN_REST)
    assert assets.gripper_reading(0.5) == pytest.approx(0.5) and assets.gripper_reading(0.85) == pytest.approx(0.83)
    values = np.array([0.0, 0.0, 0.04, 0.3, 0.85])  # per environment: its own open rest and closed stop
    per_env = torch.tensor([0.0, 0.08, 0.08, 0.05, 0.05]), torch.tensor([0.85, 0.85, 0.85, 0.82, 0.82])
    np.testing.assert_allclose(assets.gripper_reading(torch.tensor(values), *per_env).numpy(), [0.0, -0.08, 0.0, 0.3, 0.82], atol=1e-6)
    np.testing.assert_allclose(assets.gripper_reading(values), assets.gripper_reading(torch.tensor(values)).numpy(), atol=1e-9)


def test_the_scene_gripper_stops_on_the_cylinder_where_the_real_one_did():
    """The real gripper, centred on the lab's cylinder with the fingers on its top 3 cm,
    read 0.570, 0.575 and 0.575 (``recordings/gripper_on_cylinder_b.npz``)."""
    from mjlab_gen3_lite.real2sim import held_reading
    from sim2real_gen3_lite.sysid.fit import gripper_moves

    real = [m["end"] for m in gripper_moves(load(RECORDINGS / "gripper_on_cylinder_b.npz")) if m["stalled"]]
    assert len(real) == 3
    sim = held_reading(t1_task.OBJECT_RADIUS, t1_task.OBJECT_HEIGHT, overlap_m=0.03)
    assert sim["reading"] == pytest.approx(float(np.median(real)), abs=0.02)
    assert held_reading(0.03, 0.10, overlap_m=0.03)["reading"] < sim["reading"] - 0.05  # a wider cylinder stops the fingers sooner


def test_replays_for_the_arm_are_cut_one_per_mark_from_the_typical_successful_episode(tmp_path):
    from mjlab_gen3_lite.export_replay import choose, export

    first = np.array([40, -1, 36, 50, 44, 38, 41, -1])  # step of first success; -1: never
    mark = np.array([0, 0, 0, 0, 9, 9, 9, 9])
    start = np.zeros((8, 3))
    assert choose(start, first, mark, count=5) == [("mark0", 0), ("mark9", 6)]  # median length among the successes
    with pytest.raises(SystemExit, match="mark 9"):
        choose(start, np.where(mark == 9, -1, first), mark, count=5)
    spread = choose(np.random.default_rng(0).uniform(size=(8, 3)), first, np.full(8, -1), count=3)
    assert [name for name, _ in spread] == ["0", "1", "2"] and all(first[env] >= 0 for _, env in spread)

    actions = np.zeros((60, 8, 4), np.float32)
    actions[:, 0, 0] = 0.5
    np.savez(tmp_path / "rollouts.npz", action=actions, object_start=start, first_success_step=first, mark=mark, contract_hash="abc")
    paths = export(str(tmp_path / "rollouts.npz"), str(tmp_path / "out"), prefix="t1_run")
    assert [p.name for p in paths] == ["t1_run_mark0.npz", "t1_run_mark9.npz"]
    with np.load(paths[0]) as f:
        assert f["actions"].shape == (40 + 1 + 10, 4) and float(f["actions"][0, 0]) == 0.5  # up to a second past success
        assert '"mark": 0' in str(f["meta"])


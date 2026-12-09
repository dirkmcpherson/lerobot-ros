"""The T1 scene against the things it must agree with. Run in the mjlab environment:

    python -m pytest mjlab_gen3_lite/tests -q            # CPU checks
    python -m pytest mjlab_gen3_lite/tests -q --gpu      # plus the scripted grasp on the GPU
"""

import mujoco
import numpy as np
import pytest
import torch

from mjlab_gen3_lite import assets
from sim2real_gen3_lite import t1_task
from sim2real_gen3_lite.control_model import ChainKinematics

URDF = "tests/fixtures/gen3_lite.urdf"


@pytest.fixture(scope="module")
def model():
    m = assets.robot_spec().compile()
    return m, mujoco.MjData(m)


def set_joints(m, d, names, values):
    for n, v in zip(names, values, strict=True):
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)


def test_tool_frame_matches_the_driver_urdf(model):
    m, d = model
    kin = ChainKinematics(URDF, list(assets.ARM_JOINTS), "tool_frame", dtype=torch.float64)
    site = m.site("tool_frame").id
    rng = np.random.default_rng(0)
    for q in rng.uniform(-2.5, 2.5, size=(100, 6)):
        set_joints(m, d, assets.ARM_JOINTS, q)
        pos, rot = kin.fk(torch.tensor(q)[None])
        np.testing.assert_allclose(d.site_xpos[site], pos[0].numpy(), atol=5e-6)
        np.testing.assert_allclose(d.site_xmat[site].reshape(3, 3), rot[0].numpy(), atol=1e-5)


def test_gripper_mapping_opens_at_zero_and_closes_at_the_driver_limit(model):
    """Driver 0.0 is open (fingertips about 10 cm apart), 0.85 nearly closed; the
    separation falls steadily in between and brackets the cylinder's diameter."""
    m, d = model
    tips = [m.site(f"{s}_fingertip").id for s in ("right", "left")]
    gaps = []
    for value in np.linspace(0.0, 0.85, 18):
        set_joints(m, d, (*assets.ARM_JOINTS, *assets.FINGER_JOINTS), (*t1_task.TOP_DOWN, *assets.driver_to_model_gripper(value)))
        gaps.append(np.linalg.norm(d.site_xpos[tips[0]] - d.site_xpos[tips[1]]))
    assert gaps[0] > 0.09 and gaps[-1] < 0.04
    assert all(a > b for a, b in zip(gaps, gaps[1:], strict=False))
    assert gaps[0] > 2 * t1_task.OBJECT_RADIUS + 0.02 and gaps[-1] < 2 * t1_task.OBJECT_RADIUS - 0.02


def test_fingertips_point_down_below_the_tool_frame_at_the_reset_pose(model):
    m, d = model
    set_joints(m, d, (*assets.ARM_JOINTS, *assets.FINGER_JOINTS), (*t1_task.TOP_DOWN, *assets.driver_to_model_gripper(0.0)))
    tool = d.site_xpos[m.site("tool_frame").id]
    tips = np.mean([d.site_xpos[m.site(f"{s}_fingertip").id] for s in ("right", "left")], axis=0)
    np.testing.assert_allclose(tool, [0.30, 0.15, 0.20], atol=2e-3)
    np.testing.assert_allclose(tips[:2], tool[:2], atol=3e-3)
    assert 0.01 < tool[2] - tips[2] < 0.04
    # with the tool on the tool-box floor the fingertips reach the cylinder's middle without touching the table
    assert 0.0 < t1_task.TOOL_BOX[0][2] - (tool[2] - tips[2]) < t1_task.OBJECT_HEIGHT / 2


@pytest.mark.parametrize("shape", ["prism", "cylinder"])
def test_object_has_the_task_mass_and_size(shape):
    m = assets.object_spec(shape).compile()
    assert m.body_mass[m.body("object").id] == pytest.approx(t1_task.OBJECT_MASS, rel=1e-6)
    if shape == "prism":
        mesh = m.geom_dataid[m.geom("object_geom").id]
        v = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        assert np.ptp(v[:, 2]) == pytest.approx(t1_task.OBJECT_HEIGHT, abs=1e-4)
        assert np.linalg.norm(v[:, :2], axis=1).max() == pytest.approx(t1_task.OBJECT_RADIUS, abs=1e-4)


def test_shelf_and_start_region_do_not_overlap():
    shelf_near_edge = t1_task.SHELF_POSITION[1] - t1_task.SHELF_SIZE[1] / 2
    assert t1_task.START_Y[1] + t1_task.OBJECT_RADIUS < shelf_near_edge - 0.01
    for axis, (lo, hi) in enumerate((t1_task.START_X, t1_task.START_Y)):
        assert t1_task.TOOL_BOX[0][axis] <= lo and hi <= t1_task.TOOL_BOX[1][axis]


@pytest.mark.gpu
def test_scripted_pick_and_place_succeeds_through_the_command_path():
    from mjlab_gen3_lite.check_scripted_grasp import run

    result = run(num_envs=32, physics_dt=0.0025, steps=150, device="cuda:0")
    assert result["success_at_end"] >= 0.95 and result["per_command"]["ik_rejected"] == 0.0


@pytest.mark.gpu
def test_held_reset_states_hold_until_the_gripper_is_opened():
    """Training starts a share of episodes from recorded states that hold the cylinder.
    With "stay" commands the cylinder must stay held; from the on-shelf states, opening
    and rising must count as success (this is what the teacher has to discover)."""
    from mjlab.envs import ManagerBasedRlEnv

    from mjlab_gen3_lite import t1

    n = 64
    env = ManagerBasedRlEnv(t1.t1_env_cfg(t1.T1Options(num_envs=n, reset_state_fraction=1.0)), device="cuda:0")
    try:
        env.reset()
        term = t1.action_term(env)
        start = t1.object_position(env).clone()
        start_on_shelf = t1.on_shelf(env).clone()
        assert 0.25 < float(start_on_shelf.float().mean()) < 0.75  # half on the shelf, half in the air
        assert bool((start[:, 2] > assets.OBJECT_HEIGHT / 2 + 0.01).all())  # none on the table
        stay = torch.zeros(n, 4, device=env.device)
        for _ in range(15):
            env.step(stay)
        moved = (t1.object_position(env) - start).norm(dim=-1)
        assert float(moved.max()) < 0.01, f"a held cylinder moved {float(moved.max()) * 1000:.1f} mm in 1.5 s of 'stay'"
        assert bool((term.gripper_command == term.cfg.command.gripper_close_position).all())
        release = torch.tensor([0.0, 0.0, 1.0, 1.0], device=env.device).repeat(n, 1)  # up and open
        for _ in range(25):
            env.step(release)
        assert float(t1.success(env)[start_on_shelf].float().mean()) >= 0.95
    finally:
        env.close()

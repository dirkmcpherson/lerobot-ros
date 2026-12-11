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


@pytest.mark.gpu
def test_training_varies_the_scene_around_the_calibration_and_evaluation_does_not():
    """What training randomizes must land on what it names: the arm's damping (one factor
    for the whole arm, so the lag changes and the joints keep their measured ratios), the
    fingers' damping, the cylinder's mass, the finger pads' friction and nothing else on
    the robot, the gripper's open reading, and the position the teacher is told."""
    from mjlab.envs import ManagerBasedRlEnv

    from mjlab_gen3_lite import t1, tasks

    def build(opt):
        cfg = t1.t1_env_cfg(opt)
        cfg.seed = 3
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        env.reset()
        return env

    def read(env):
        m, robot, obj = env.sim.model, env.scene["robot"], env.scene["object"]
        names, geoms, dofs = robot.joint_names, robot.indexing.geom_ids, robot.indexing.joint_v_adr
        damping, friction = torch.as_tensor(m.dof_damping), torch.as_tensor(m.geom_friction)[..., 0]
        finger = torch.tensor(["finger" in g for g in robot.geom_names], device=friction.device)
        return {
            "arm": damping[:, dofs[[names.index(j) for j in assets.ARM_JOINTS]]],
            "finger": damping[:, dofs[[names.index(j) for j in assets.FINGER_JOINTS]]],
            "mass": torch.as_tensor(m.body_mass)[:, obj.indexing.body_ids].sum(-1),
            "pad_friction": friction[:, geoms[finger]], "other_friction": friction[:, geoms[~finger]],
        }

    env = build(t1.T1Options(num_envs=8))
    try:
        nominal = {k: v[0].clone() for k, v in read(env).items()}
        for value in read(env).values():  # the scene evaluations run in is the calibrated one, the same in every environment
            assert float((value - value[0]).abs().max()) == 0.0
        assert float(nominal["mass"]) == pytest.approx(assets.OBJECT_MASS, rel=1e-4)
        assert float(t1.action_term(env).object_bias.abs().max()) == 0.0
        np.testing.assert_allclose(t1.obs_privileged(env)[:, :3].cpu(), (t1.object_position(env) - t1.tool_position(env)).cpu(), atol=1e-6)
        # An evaluation can start the object on marks of the contract's grid, as the arm run does.
        from mjlab_gen3_lite.evaluate import place_on_marks

        grid = [[0.26, 0.06, 0.043], [0.30, 0.10, 0.043], [0.38, 0.14, 0.043]]
        which = place_on_marks(env, grid, [2, 0])
        assert which.tolist() == [2, 0] * 4
        at = t1.object_position(env).cpu().numpy()
        np.testing.assert_allclose(at[:, :2], [grid[2][:2], grid[0][:2]] * 4, atol=1e-6)
        np.testing.assert_allclose(at[:, 2], assets.OBJECT_HEIGHT / 2, atol=2e-3)
        for _ in range(5):  # and it stands there
            env.step(torch.zeros(8, 4, device=env.device))
        np.testing.assert_allclose(t1.object_position(env).cpu().numpy()[:, :2], at[:, :2], atol=1e-3)
        with pytest.raises(ValueError, match="grid has 3 marks"):
            place_on_marks(env, grid, [3])
    finally:
        env.close()

    opt = tasks.training_options()
    opt.num_envs, opt.reset_state_fraction = 64, 0.0
    env = build(opt)
    try:
        got, term = read(env), t1.action_term(env)
        arm = got["arm"] / nominal["arm"]
        lo, hi = opt.arm_damping_scale
        assert lo <= float(arm.min()) < lo + 0.1 and hi - 0.15 < float(arm.max()) <= hi
        assert float((arm.max(1).values - arm.min(1).values).max()) < 1e-4  # one factor per environment
        finger = got["finger"] / nominal["finger"]
        lo, hi = opt.gripper_damping_scale
        assert lo <= float(finger.min()) < lo + 0.1 and hi - 0.15 < float(finger.max()) <= hi
        mass = got["mass"] / nominal["mass"]
        lo, hi = opt.object_mass_scale
        assert lo * 0.99 <= float(mass.min()) < 0.8 and 1.6 < float(mass.max()) <= hi * 1.01
        pads = got["pad_friction"] / nominal["pad_friction"]
        lo, hi = opt.finger_friction_scale
        assert lo <= float(pads.min()) < 0.6 and 0.85 < float(pads.max()) <= hi
        assert float((got["other_friction"] - nominal["other_friction"]).abs().max()) == 0.0
        reading = term.gripper_position()  # every gripper starts open; open reads from 0 down to minus the rest offset
        assert -opt.gripper_open_rest[1] - 1e-3 <= float(reading.min()) < -0.04 and float(reading.max()) <= 1e-3
        assert float(term._bias.abs().max()) <= opt.command_bias_rad and float(term._bias.abs().max()) > 0.5 * opt.command_bias_rad
        bias = term.object_bias
        assert 0.5 * opt.object_position_bias_m < float(bias.abs().max()) <= opt.object_position_bias_m and float(bias[:, 2].abs().max()) == 0.0
        true = t1.object_position(env) - t1.tool_position(env)
        np.testing.assert_allclose((t1.obs_privileged(env)[:, :3] - true).cpu(), bias.cpu(), atol=1e-6)
    finally:
        env.close()


@pytest.mark.gpu
def test_the_shipped_teacher_places_the_cylinder_when_fed_as_on_the_arm():
    """config/sim2real/policies/teacher_t1_run6 in today's scene, its object position from
    the robot side's known-start tracker (arm run R0), and the held offset its contract
    gives that tracker against where it carries the cylinder here."""
    from pathlib import Path

    from mjlab_gen3_lite.evaluate import evaluate, measure_held_offset
    from sim2real_gen3_lite.contract import Contract

    shipped = Path(__file__).parents[2] / "config" / "sim2real" / "policies" / "teacher_t1_run6"
    result = evaluate(str(shipped), num_envs=40, privileged="known_start", placement_error_m=0.005, marks=[0, 3, 16, 19, 9])
    assert result["success_at_end"] >= 0.9, result
    assert result["per_command_before_success"]["guard_blocked"] == 0 and result["per_command_before_success"]["ik_rejected"] == 0

    contract = Contract.load(shipped / "contract.json")
    policy = torch.jit.load(str(shipped / contract.policy_file), map_location="cuda:0").eval()
    held = measure_held_offset(policy, num_envs=32)
    assert held is not None and held["environments"] >= 24
    np.testing.assert_allclose(held["offset"], contract.start_region["held_offset"], atol=0.01)


@pytest.mark.gpu
def test_episodes_start_from_the_bank_and_their_outcomes_reach_the_state_they_started_from():
    """The shipped pool in today's scene. Opening the gripper and rising is all a
    near-goal state needs. (From a grasp in the air it drops the cylinder, which lands
    standing on the shelf when it was already over it.)"""
    from mjlab.envs import ManagerBasedRlEnv

    from mjlab_gen3_lite import t1
    from mjlab_gen3_lite.bank import FAMILIES, BankConfig

    n, steps = 64, 30
    options = t1.T1Options(num_envs=n, episode_s=steps * t1.CONTROL_PERIOD, bank=BankConfig(size=64, sampler="uniform", families=("grasp", "near_goal")))
    cfg = t1.t1_env_cfg(options)
    cfg.seed = 3
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset()
        bank = t1.bank_of(env, options.bank)
        first = bank.assigned.clone()
        family = bank.family[first]
        assert len(bank) == 64 and set(family.tolist()) == {FAMILIES.index("grasp"), FAMILIES.index("near_goal")}
        torch.testing.assert_close(env.scene["robot"].data.joint_pos[:, t1.state_joint_ids(env)], bank.joints[first], atol=1e-4, rtol=0)
        torch.testing.assert_close(t1.object_position(env), bank.object_pose[first, :3], atol=1e-4, rtol=0)
        assert bank.sampler.visits.sum() == 0  # nothing has ended yet

        open_and_rise = torch.tensor([0.0, 0.0, 1.0, 1.0], device="cuda:0").repeat(n, 1)
        for _ in range(steps):
            env.step(open_and_rise)
        assert bank.sampler.visits.sum() == n and torch.equal(bank.sampler.visits, torch.bincount(first, minlength=64))
        rate, near = bank.sampler.success_rate(), bank.family == FAMILIES.index("near_goal")
        tried = bank.sampler.kept > 0
        assert rate[near & tried].mean() > 0.9
        log = env.extras["log"]
        # The outcomes the bank was given are the environment's own "success at the end of the episode".
        ended_in_success = float((rate * bank.sampler.kept).sum() / n)
        assert ended_in_success == pytest.approx(float(log["Episode_Metrics/success"]), abs=1e-6) and 0.5 < ended_in_success < 1.0
        assert log["Curriculum/bank/success_near_goal"] > 0.9 and log["Curriculum/bank/success_grasp"] < log["Curriculum/bank/success_near_goal"]
        assert log["Curriculum/bank/share_grasp"] + log["Curriculum/bank/share_near_goal"] == pytest.approx(1.0, abs=1e-4)
        assert log["Curriculum/bank/share_start"] == 0.0 and log["Curriculum/bank/median_visits"] >= 1.0
        assert (bank.assigned >= 0).all() and env.episode_length_buf.max() == 0  # every environment is in its second episode

        # rsl_rl starts training with every environment's clock at a random time. Episodes
        # cut short that way say nothing about the state they started from: left out.
        env.episode_length_buf[:] = env.max_episode_length - 5
        for _ in range(5):
            env.step(open_and_rise)
        assert env.episode_length_buf.max() == 0 and bank.sampler.visits.sum() == n
        for _ in range(steps):
            env.step(open_and_rise)
        assert bank.sampler.visits.sum() == 2 * n  # and the whole episodes after them count again
    finally:
        env.close()

    with pytest.raises(ValueError, match="two ways to start"):
        t1.t1_env_cfg(t1.T1Options(num_envs=4, reset_state_fraction=0.5, bank=BankConfig()))


@pytest.mark.gpu
def test_the_shipped_pools_states_stay_put_when_an_episode_starts_from_them():
    """The check the bank file was filtered by, on 64 states of each family: loaded, and
    nothing commanded for 2 s. A cylinder let go 5 cm above the table does not pass."""
    from mjlab_gen3_lite import bank, reset_states

    with np.load(bank.DEFAULT_FILE) as f:
        rows = np.concatenate([np.flatnonzero(f["family"] == i)[:64] for i in range(len(bank.FAMILIES))])
        states = {k: f[k][np.append(rows, rows[0])] for k in ("joints", "object_pose", "closed")}
    states["object_pose"][-1, 2] += 0.05
    kept = reset_states.stays_put(states)
    assert kept[:-1].all() and not kept[-1], np.flatnonzero(~kept)


@pytest.mark.gpu
def test_the_joint_loop_gets_the_controllers_desired_state_late_by_the_delay():
    """The delay line (mjlab's DelayBuffer): each physics step the arm's target is what the
    trajectory controller wanted ``delay`` earlier, and the joints at the reset until then."""
    from mjlab.envs import ManagerBasedRlEnv

    from mjlab_gen3_lite import t1

    late = 3
    env = ManagerBasedRlEnv(t1.t1_env_cfg(t1.T1Options(num_envs=4, delay_range_s=(late * assets.PHYSICS_DT,) * 2)), device="cuda:0")
    try:
        env.reset()
        term = t1.action_term(env)
        at_reset, desired, target = term.arm_joints().clone(), [], []
        advance, set_target = term.traj.advance, term._entity.set_joint_position_target

        def watched_advance(dt):
            out = advance(dt)
            desired.append(out[0].clone())
            return out

        def watched_target(value, joint_ids=None, env_ids=None):
            if joint_ids is term._arm_ids:
                target.append(value.clone())
            return set_target(value, joint_ids=joint_ids, env_ids=env_ids)

        term.traj.advance, term._entity.set_joint_position_target = watched_advance, watched_target
        move = torch.tensor([1.0, -0.5, -1.0, 0.0], device="cuda:0").repeat(4, 1)
        for _ in range(3):
            env.step(move)
        assert len(target) == len(desired) == 3 * env.cfg.decimation and len(target) > 2 * late
        assert (desired[-1] - at_reset).abs().max() > 0.01  # the controller did move
        for k, value in enumerate(target):
            assert torch.equal(value, desired[k - late] if k >= late else at_reset), k
    finally:
        env.close()


@pytest.mark.gpu
def test_checkpoints_are_compared_from_table_starts_and_from_held_out_reaching_states(tmp_path):
    """The comparison's two start sets with the shipped teacher, which trained from
    neither the bank nor any reaching state: it places from the table, and from reaching
    states less often (69% of 2,048 on 11 Dec 2026)."""
    from pathlib import Path

    from mjlab.envs import ManagerBasedRlEnv

    from mjlab_gen3_lite import t1
    from mjlab_gen3_lite.bank import BankConfig
    from mjlab_gen3_lite.compare import checkpoints, rollout
    from sim2real_gen3_lite.contract import Contract

    for name in ("model_100.pt", "model_50.pt", "model_1000.pt", "model_final.pt", "events.out"):
        (tmp_path / name).touch()
    assert [i for i, _ in checkpoints(tmp_path)] == [50, 100, 1000]

    shipped = Path(__file__).parents[2] / "config" / "sim2real" / "policies" / "teacher_t1_run6"
    contract = Contract.load(shipped / "contract.json")
    policy = torch.jit.load(str(shipped / contract.policy_file), map_location="cuda:0").eval()
    held_out = BankConfig(families=("reaching",), sampler="uniform", skip=512, size=2048)
    results = {}
    for name, options in (("table", t1.T1Options(num_envs=64, episode_s=16.0)), ("reaching", t1.T1Options(num_envs=64, episode_s=16.0, bank=held_out))):
        cfg = t1.t1_env_cfg(options)
        cfg.seed = 1
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        try:
            results[name] = rollout(env, policy, 150)
            if options.bank is not None:
                bank = t1.bank_of(env, options.bank)
                assert len(bank) == 2048 and (bank.family[bank.assigned] == 1).all() and bank.sampler.visits.sum() == 0  # no episode ended
        finally:
            env.close()
    assert results["table"] >= 0.95 and 0.4 < results["reaching"] < 0.9, results

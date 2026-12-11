"""Guard replay against the real mesh guard (needs the kortex meshes, not ROS)."""

import numpy as np
import pytest

from sim2real_gen3_lite.guard_replay import make_guard, replay

from .conftest import KORTEX_SRC

TOP_DOWN = [0.323, -0.356, 1.508, 1.571, 1.278, -0.201]


@pytest.mark.skipif(not (KORTEX_SRC / "kortex_description").is_dir(), reason="kortex_description meshes not found")
def test_replay_passes_a_descent_inside_the_box_and_blocks_one_into_the_table(urdf_path, kinematics):
    guard = make_guard(urdf_path, str(KORTEX_SRC))
    pos, rot = kinematics.fk(TOP_DOWN)

    def descent(z_end, steps=12):
        q, out = np.array(TOP_DOWN), []
        for z in np.linspace(pos[2], z_end, steps):
            q, _, _ = kinematics.ik(q, [pos[0], pos[1], z], rot)
            out.append(q.copy())
        return np.array(out)

    safe, bad = descent(0.06), descent(-0.03)
    commands = np.stack([safe, bad], axis=1)  # (T, 2, 6)
    measured = np.concatenate([commands[:1], commands[:-1]])  # the arm is where the last command put it
    grip = np.zeros(commands.shape[:2])
    result = replay(guard, commands, measured, grip, grip)
    assert result["commands"] == 24 and result["blocked"] >= 1
    assert result["episodes_with_a_block"] == 0.5 and not result["passes_gate"]
    only_safe = replay(guard, commands[:, :1], measured[:, :1], grip[:, :1], grip[:, :1])
    assert only_safe["blocked"] == 0 and only_safe["passes_gate"]


@pytest.mark.skipif(not (KORTEX_SRC / "kortex_description").is_dir(), reason="kortex_description meshes not found")
def test_the_guard_can_be_built_from_a_task_configuration_with_its_no_go_boxes(urdf_path, tmp_path, monkeypatch, capsys):
    """A no-go box in the task configuration is part of the guard the replay uses, from
    the command line too: commands that pass with the shipped configuration are blocked
    when the configuration puts a box in their way."""
    import json
    from pathlib import Path

    from sim2real_gen3_lite import guard_replay
    from sim2real_gen3_lite.guard_replay import robot_config

    shipped = Path(__file__).parents[1] / "config" / "sim2real" / "t1_real_teacher.json"
    plain = make_guard(urdf_path, str(KORTEX_SRC), robot_config(shipped))
    assert plain.assess(TOP_DOWN, 0.0)[0] == 0.0
    body = json.loads(shipped.read_text())
    body["robot"]["no_go_boxes"] = [{"name": "post", "min": [0.27, 0.12, 0.0], "max": [0.33, 0.18, 0.25]}]  # up between the open fingers at the reset pose
    (tmp_path / "boxed.json").write_text(json.dumps(body))
    boxed = make_guard(urdf_path, str(KORTEX_SRC), robot_config(tmp_path / "boxed.json"))
    violation, reason = boxed.assess(TOP_DOWN, 0.0)
    assert violation > 0 and "no-go box 'post'" in reason

    # The command line: the arm holds the reset pose, then is commanded 2 cm of joint_2 away and back.
    q = np.array(TOP_DOWN)
    commands = np.stack([q, q + [0, 0.02, 0, 0, 0, 0], q])[:, None]  # (3, 1, 6)
    np.savez(tmp_path / "rollouts.npz", joint_command=commands, measured_joints=np.repeat(q[None, None], 3, axis=0),
             gripper_command=np.zeros((3, 1)), measured_gripper=np.zeros((3, 1)))
    results = {}
    for name, path in (("shipped", shipped), ("boxed", tmp_path / "boxed.json")):
        monkeypatch.setattr("sys.argv", ["guard_replay", str(tmp_path / "rollouts.npz"), "--urdf", urdf_path,
                                         "--kortex", str(KORTEX_SRC), "--robot-config", str(path)])
        with pytest.raises(SystemExit) as done:
            guard_replay.main()
        results[name] = (done.value.code, json.loads(capsys.readouterr().out))
    assert results["shipped"][0] == 0 and results["shipped"][1]["blocked"] == 0
    assert results["boxed"][0] == 1 and results["boxed"][1]["blocked"] >= 1 and "no-go box 'post'" in str(results["boxed"][1]["reasons"])

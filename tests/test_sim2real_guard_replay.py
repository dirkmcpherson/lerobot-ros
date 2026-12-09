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

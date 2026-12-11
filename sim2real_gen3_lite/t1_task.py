"""Task T1 (cylinder to shelf): the numbers both sides must share. Torch-free.

The training scene (``mjlab_gen3_lite``) is built from these; the robot configurations in
``config/sim2real`` must equal them, which ``tests/test_sim2real_contract_runner.py``
checks.
"""

from .control_model.command_path import CommandPathConfig, GuardProxy
from .control_model.limits import EeLimitValues

CONTROL_PERIOD = 0.1
TOP_DOWN = (0.323, -0.356, 1.508, 1.571, 1.278, -0.201)  # tool at (0.30, 0.15, 0.20), pointing down
TOOL_BOX = ((0.24, 0.04, 0.05), (0.40, 0.28, 0.24))  # the repo's Genesis task box
# The straight joint path from Kinova's home pose to TOP_DOWN leaves the workspace guard's
# box (tool at x 0.546; the box ends at 0.45). Through this pose, arm folded and wrist
# straight (tool at 0.25, 0.20, 0.34), both legs stay inside. Driven on the arm 9 Dec 2026.
RESET_VIA = (0.7, 0.55, 2.3, 0.0, 0.0, 0.0)

# The lab's cylinder, measured 9 Dec 2026: 2 in across, 3 3/8 in tall, rigid. It has not
# been weighed; training randomizes the mass around this guess.
OBJECT_RADIUS, OBJECT_HEIGHT, OBJECT_MASS = 0.0254, 0.086, 0.085
SHELF_POSITION, SHELF_SIZE = (0.32, 0.24, 0.04), (0.12, 0.10, 0.08)
# Object start region on the table (cylinder centre), clear of the shelf.
START_X, START_Y = (0.26, 0.38), (0.06, 0.14)
EPISODE_S = 15.0


def command_config(urdf_path: str) -> CommandPathConfig:
    """The command path T1 is trained under: ``Gen3LiteHilConfig`` defaults with the
    task's tool box, the top-down reset pose and the gripper in use."""
    return CommandPathConfig(
        urdf_path=urdf_path, reset_joint_positions=list(TOP_DOWN), use_gripper=True,
        limits=EeLimitValues(box_min=list(TOOL_BOX[0]), box_max=list(TOOL_BOX[1]), control_period_s=CONTROL_PERIOD),
        guard=GuardProxy(enabled=True),
    )

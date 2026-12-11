"""The T1 scene's parts, built from the calibrated restock model.

The arm, gripper, finger contact values and actuator gains come from
``kinova_restock_10hz`` (``kinova_gen3lite_restock.xml``, fitted to 52 real demos on
MuJoCo 3.3.7). Set ``KINOVA_RESTOCK_ASSETS`` to its ``assets`` directory. Changes made
here, all in code so the source file stays untouched:

  * the restock scene (tables, shelf, cans, scene cameras) is removed; the base goes to
    the world origin so the world frame is the robot's base frame, table top at z = 0;
  * a ``tool_frame`` site is added where the real driver's URDF has it (0.130 m along
    the wrist's z axis, yawed 90 degrees), and a ``wrist`` camera is kept;
  * the T1 cylinder and shelf are separate entities (mjlab allows one free body each).

Calibration to the real arm. The restock model was fitted to an arm under the stock
controller yaml. On 9 Dec 2026 this arm was recorded under the streaming yaml
(``recordings/``, ``docs/GEN3_LITE_REAL2SIM_RESULTS.md``), and three things are set from
those recordings here, by ``python -m mjlab_gen3_lite.real2sim --fit``:

  * ``ARM_DAMPING_SCALE``: a joint's damping over its actuator gain is its lag behind a
    moving command. As shipped that is 50 ms on every joint; the real arm lags 20 to 32 ms;
  * ``FINGER_DAMPING_SCALE``: the fingers close at their force limit over their damping,
    0.40 driver units/s as shipped against 1.52 measured;
  * ``gripper_reading``: what the driver reports at the two ends of the travel.

``mjlab_gen3_lite/tests/test_real2sim.py`` holds the model to the recordings.

Gripper convention. The real driver reports ``right_finger_bottom_joint`` as 0.0 open to
0.85 closed. The restock model's joint of the same name runs the other way round
(0.96 open, about 0.11 at the driver's 0.85): the ROS 2 URDF flips the axis. The two
agree on finger separation when model angle = 0.96 - driver value, which is what
``driver_to_model_gripper`` applies. The distal links follow the restock model's own
coupling, not the URDF's.
"""

import os
from pathlib import Path

import mujoco
import numpy as np

# T1's object and shelf, shared with the robot side; re-exported for the scene code.
from sim2real_gen3_lite.t1_task import (  # noqa: F401
    OBJECT_HEIGHT,
    OBJECT_MASS,
    OBJECT_RADIUS,
    SHELF_POSITION,
    SHELF_SIZE,
)

ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
FINGER_JOINTS = ("right_finger_bottom_joint", "left_finger_bottom_joint", "right_finger_tip_joint", "left_finger_tip_joint")
GRIPPER_MODEL_OPEN = 0.96
TOOL_OFFSET_Z = 0.130  # end_effector_link -> tool_frame, from the driver's URDF
PHYSICS_DT = 0.0025

# Multipliers on the restock model's joint damping (see "Calibration" above).
ARM_DAMPING_SCALE = (0.63, 0.41, 0.53, 0.44, 0.41, 0.44)  # lags 31, 21, 27, 22, 21, 22 ms
FINGER_DAMPING_SCALE = 0.267  # 1.5 driver units/s
# The driver's reading at the ends of the travel. Asked to open (0.0), the real gripper
# runs on to its stop and reads -0.072, then relaxes to about -0.02 over a few seconds.
# Asked to close on nothing (0.85), it stops at 0.830.
GRIPPER_OPEN_REST = 0.04
GRIPPER_CLOSED_STOP = 0.83
GRIPPER_REST_BAND = 0.08  # the reading follows the joint again this far from the open end


def gripper_reading(value, open_rest=GRIPPER_OPEN_REST, closed_stop=GRIPPER_CLOSED_STOP):
    """The model's gripper value (0 open .. 0.85 closed, from the joint) -> what the real
    driver would report. ``value`` is a float, a numpy array or a torch tensor;
    ``open_rest`` and ``closed_stop`` may be per-environment tensors."""
    if hasattr(value, "clamp"):  # torch
        stop = closed_stop if hasattr(closed_stop, "shape") else value.new_tensor(closed_stop)
        return value.minimum(stop) - open_rest * (1.0 - value / GRIPPER_REST_BAND).clamp(0.0, 1.0)
    value = np.asarray(value, float)
    out = np.minimum(value, closed_stop) - open_rest * np.clip(1.0 - value / GRIPPER_REST_BAND, 0.0, 1.0)
    return float(out) if out.ndim == 0 else out


def restock_xml() -> Path:
    root = os.environ.get("KINOVA_RESTOCK_ASSETS", str(Path.home() / "workspace/kinova_restock_10hz/kinova_restock/assets"))
    path = Path(root) / "kinova_gen3lite_restock.xml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: set KINOVA_RESTOCK_ASSETS to the restock repo's assets directory")
    return path


def driver_to_model_gripper(value):
    """Driver gripper value (0 open .. 0.85 closed) -> the four finger joint targets
    (right bottom, left bottom, right tip, left tip) of the restock model."""
    theta = GRIPPER_MODEL_OPEN - value
    tip = -0.676 * theta + 0.149
    return theta, -theta, tip, tip


def robot_spec(arm_damping_scale=None, finger_damping_scale: float | None = None) -> mujoco.MjSpec:
    """The arm and gripper of the T1 scene. The damping scales default to the calibrated
    ones; ``real2sim`` passes others to fit them."""
    spec = mujoco.MjSpec.from_file(str(restock_xml()))
    arm_scale = ARM_DAMPING_SCALE if arm_damping_scale is None else arm_damping_scale
    finger_scale = FINGER_DAMPING_SCALE if finger_damping_scale is None else finger_damping_scale
    for name, scale in (*zip(ARM_JOINTS, arm_scale, strict=True), *((n, finger_scale) for n in FINGER_JOINTS)):
        joint = spec.joint(name)
        joint.damping = [float(joint.damping[0]) * float(scale), *(float(v) for v in joint.damping[1:])]
    for name in ("bottle", "goal"):
        spec.delete(spec.body(name))
    for name in ("floor", "pick_table", "undershelf_table", "shelf"):
        spec.delete(spec.geom(name))
    for pair in list(spec.pairs):
        spec.delete(pair)
    for cam in list(spec.cameras):
        if cam.name != "wrist":
            spec.delete(cam)
    for light in list(spec.lights):
        spec.delete(light)
    spec.body("robot_mount").pos = (0.0, 0.0, 0.0)
    wrist = spec.body("end_effector_link")
    # rpy (0, 0, pi/2) as a quaternion: the URDF's tool_frame
    wrist.add_site(name="tool_frame", pos=(0.0, 0.0, TOOL_OFFSET_Z), quat=(np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)), size=(0.004,) * 3, group=4)
    _add_fingertip_sites(spec)
    for i, body in enumerate(spec.bodies):  # name the geoms: mjlab's collision and randomization terms select by name
        for j, geom in enumerate(body.geoms):
            if not geom.name:
                geom.name = f"{body.name}_geom{j}" if body.name else f"geom_{i}_{j}"
    return spec


def _add_fingertip_sites(spec: mujoco.MjSpec, band: float = 0.01) -> None:
    """A site at each finger's tip: the mean of the distal link's mesh vertices within
    ``band`` of its far end (the direction the open gripper points). Their midpoint is
    the grasp point, as in the repo's Genesis backend."""
    model = spec.compile()
    data = mujoco.MjData(model)
    for name, value in zip(FINGER_JOINTS, driver_to_model_gripper(0.0), strict=True):
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_forward(model, data)
    wrist = model.body("end_effector_link").id
    out = data.xmat[wrist].reshape(3, 3)[:, 2]  # the tool axis, pointing away from the wrist
    for side in ("right", "left"):
        body = model.body(f"{side}_finger_dist_link").id
        geom = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body)
        mesh = model.geom_dataid[geom]
        verts = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        world = data.geom_xpos[geom] + verts @ data.geom_xmat[geom].reshape(3, 3).T
        reach = world @ out
        tip = world[reach > reach.max() - band].mean(axis=0)
        local = data.xmat[body].reshape(3, 3).T @ (tip - data.xpos[body])
        spec.body(f"{side}_finger_dist_link").add_site(name=f"{side}_fingertip", pos=local, size=(0.003,) * 3, group=4)


def object_spec(shape: str = "prism", sides: int = 24, radius: float | None = None, height: float | None = None) -> mujoco.MjSpec:
    """The cylinder, with the restock can's contact values.

    ``shape="prism"`` (default) models it as a convex mesh, a regular prism with
    ``sides`` sides circumscribing nothing and inscribed in the cylinder's radius.
    MuJoCo Warp gives a primitive cylinder one contact point against a box or a mesh
    (multi-contact exists for box and mesh pairs only), so a primitive cylinder
    standing on the shelf or held between the fingers rests on a single point and
    jitters; the prism gets a contact patch. ``shape="cylinder"`` is the primitive,
    kept for comparison (see ``check_rest``).
    """
    radius, height = OBJECT_RADIUS if radius is None else radius, OBJECT_HEIGHT if height is None else height
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="object_free")
    common = dict(name="object_geom", mass=OBJECT_MASS, contype=1, conaffinity=3, condim=3, friction=(0.20, 0.002, 0.0001),
                  solref=(0.006, 1.40), rgba=(0.90, 0.45, 0.12, 1.0))
    if shape == "cylinder":
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(radius, height / 2, 0.0), **common)
    elif shape == "prism":
        angles = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
        ring = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
        verts = np.concatenate([np.column_stack([ring, np.full(sides, z)]) for z in (-height / 2, height / 2)])
        spec.add_mesh(name="object_prism", uservert=verts.astype(np.float32).ravel().tolist())
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="object_prism", **common)
    else:
        raise ValueError(f"unknown object shape {shape!r}")
    return spec


def shelf_spec() -> mujoco.MjSpec:
    """A block the cylinder is placed on. Fixed; its top is the placing surface."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="shelf")
    body.add_geom(name="shelf_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=tuple(s / 2 for s in SHELF_SIZE),
                  contype=1, conaffinity=3, condim=3, priority=1, friction=(0.50, 0.005, 0.0001), solref=(0.006, 1.0),
                  rgba=(0.72, 0.82, 0.90, 1.0))
    return spec

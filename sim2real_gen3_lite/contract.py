"""The contract between the training side and the robot side.

One JSON file travels with every exported policy. The training side writes it from the
configuration it trained under; the robot side refuses to run a policy whose contract
does not match the live robot configuration. It pins down everything the two sides must
agree on and have, in this repo's history, disagreed on silently (image scaling, action
meaning, limits):

  * observation: scalar keys in order, cameras with size, crop, resize and colour order,
    how many frames of history, whether the previous applied action is an input;
  * action: keys, the gripper code, the control period;
  * command path: every number ``Gen3LiteHil.send_action`` reads (limits, IK rules, joint
    cap, tool box, frozen orientation, guard plane and boxes) and a signature of the
    kinematic chain;
  * what the simulated arm was (trajectory controller mode, actuator response), for the
    record and for system identification to compare against;
  * cameras: intrinsics and pose in the base frame, with the tolerance trained for;
  * the start region and evaluation grid the policy was trained and is to be tested on;
  * the policy file's hash.

This module imports torch and the standard library only, so the training environment
can use it too.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .control_model.command_path import CommandPathConfig
from .control_model.kinematics import ChainKinematics

CONTRACT_VERSION = 1
STATE_KEYS = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos", "ee.x", "ee.y", "ee.z"]
ACTION_KEYS = ["delta_x", "delta_y", "delta_z", "gripper"]


class ContractMismatch(RuntimeError):
    """The live configuration differs from what the policy was trained under."""


@dataclass
class CameraSpec:
    # Size delivered by the robot's camera (before preprocessing).
    height: int = 128
    width: int = 128
    # Crop applied to the delivered frame, [top, left, height, width]; None: no crop.
    crop: list[int] | None = None
    # Size the policy sees, [height, width], after cropping. Area interpolation.
    resize: list[int] = field(default_factory=lambda: [128, 128])
    color_order: str = "rgb"
    # Pinhole intrinsics of the delivered frame [fx, fy, cx, cy] (pixels), and the camera
    # pose in the base frame (position m, quaternion w x y z, OpenCV axes: z forward).
    intrinsics: list[float] | None = None
    position: list[float] | None = None
    quaternion: list[float] | None = None
    # What the policy was trained to tolerate.
    position_tolerance_m: float = 0.003
    rotation_tolerance_deg: float = 3.0


@dataclass
class ObservationSpec:
    state_keys: list[str] = field(default_factory=lambda: list(STATE_KEYS))
    cameras: dict[str, CameraSpec] = field(default_factory=dict)
    # Frames per camera the policy sees, newest last. 1: the current frame only.
    image_history: int = 1
    # Append the previous applied action (3 numbers, normalised) and the previous gripper
    # command (1 number) to the state vector.
    previous_action: bool = True
    # Extra inputs only a state teacher gets (plan, arm R0), in order: object position
    # relative to the tool, then the shelf position in the base frame. Empty for a student.
    privileged_keys: list[str] = field(default_factory=list)


@dataclass
class SimulatedArm:
    """What stood in for the real arm during training (plan section 3, items 8 and 9)."""

    trajectory_start: str = "desired"
    trajectory_interpolation: str = "linear"
    action_time_s: float = 0.2
    actuator_delay_s: list[float] = field(default_factory=lambda: [0.0, 0.0])  # randomization range
    actuator_natural_freq_hz: list[float] = field(default_factory=lambda: [8.0, 8.0])
    actuator_damping_ratio: list[float] = field(default_factory=lambda: [1.0, 1.0])
    simulator: str = ""


@dataclass
class Contract:
    task: str = "T1_cylinder_to_shelf"
    robot_type: str = "gen3_lite_hil"
    control_period_s: float = 0.1
    observation: ObservationSpec = field(default_factory=ObservationSpec)
    action_keys: list[str] = field(default_factory=lambda: list(ACTION_KEYS))
    gripper_code: dict[str, int] = field(default_factory=lambda: {"close": 0, "stay": 1, "open": 2})
    command_path: dict = field(default_factory=dict)  # CommandPathConfig.to_dict() without urdf_path
    kinematics_signature: str = ""
    simulated_arm: SimulatedArm = field(default_factory=SimulatedArm)
    # Object start region (base frame, m) and the fixed evaluation grid inside it.
    start_region: dict = field(default_factory=dict)
    evaluation_grid: list[list[float]] = field(default_factory=list)
    episode_s: float = 15.0
    policy_file: str = "policy.pt"
    policy_sha256: str = ""
    notes: str = ""
    version: int = CONTRACT_VERSION

    # ------------------------------------------------------------------ io

    def to_dict(self) -> dict:
        return asdict(self)

    def content_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def save(self, path: str | Path) -> None:
        body = self.to_dict()
        body["hash"] = self.content_hash()
        Path(path).write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_dict(cls, body: dict) -> "Contract":
        body = dict(body)
        body.pop("hash", None)
        obs = dict(body.get("observation", {}))
        obs["cameras"] = {k: CameraSpec(**v) for k, v in obs.get("cameras", {}).items()}
        body["observation"] = ObservationSpec(**obs)
        body["simulated_arm"] = SimulatedArm(**body.get("simulated_arm", {}))
        return cls(**body)

    @classmethod
    def load(cls, path: str | Path) -> "Contract":
        body = json.loads(Path(path).read_text())
        stored = body.get("hash")
        contract = cls.from_dict(body)
        if contract.version != CONTRACT_VERSION:
            raise ContractMismatch(f"Contract version {contract.version}, this code reads {CONTRACT_VERSION}")
        if stored != contract.content_hash():
            raise ContractMismatch(f"{path}: content does not match its hash (edited by hand, or truncated)")
        return contract

    # ------------------------------------------------------------------ derived

    @property
    def state_dim(self) -> int:
        return len(self.observation.state_keys) + (4 if self.observation.previous_action else 0)

    def command_path_config(self, urdf_path: str) -> CommandPathConfig:
        return CommandPathConfig.from_dict({**self.command_path, "urdf_path": urdf_path})


# ---------------------------------------------------------------------- building blocks


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kinematics_signature(urdf_path: str, joint_names: list[str], frame: str) -> str:
    """Hash of the kinematic chain (joint origins, axes, tool offset), rounded to 1e-6, so
    two URDF files for the same arm agree whatever their formatting or mesh paths."""
    kin = ChainKinematics(urdf_path, joint_names, frame, dtype=torch.float64)
    parts = torch.cat([kin._pre.flatten(), kin._axes.flatten(), kin._post.flatten()])
    rounded = [round(float(v), 6) + 0.0 for v in parts]  # + 0.0 turns -0.0 into 0.0
    return hashlib.sha256(json.dumps(rounded).encode()).hexdigest()[:16]


def command_path_dict(cfg: CommandPathConfig) -> dict:
    d = cfg.to_dict()
    d.pop("urdf_path")
    return d


def preprocess_image(frame: torch.Tensor, spec: CameraSpec) -> torch.Tensor:
    """Camera frame(s) (..., H, W, 3) uint8 -> what the policy sees (..., h, w, 3) uint8.

    Both sides call this function: the training side on its renders, the robot side on
    the real frames.
    """
    if frame.dtype != torch.uint8:
        raise ContractMismatch(f"Camera frames must be uint8 in 0..255, got {frame.dtype}")
    if tuple(frame.shape[-3:]) != (spec.height, spec.width, 3):
        raise ContractMismatch(f"Camera frame is {tuple(frame.shape[-3:])}, contract says {(spec.height, spec.width, 3)}")
    if spec.crop is not None:
        top, left, h, w = spec.crop
        frame = frame[..., top : top + h, left : left + w, :]
    if list(frame.shape[-3:-1]) != list(spec.resize):
        lead = frame.shape[:-3]
        x = frame.reshape(-1, *frame.shape[-3:]).permute(0, 3, 1, 2).float()
        x = torch.nn.functional.interpolate(x, size=tuple(spec.resize), mode="area")
        frame = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).reshape(*lead, *spec.resize, 3)
    return frame


# ---------------------------------------------------------------------- the check

# Command-path fields where the two sides may differ: the guard's sphere proxy exists only
# in simulation.
_SIM_ONLY = {("guard", "spheres_open"), ("guard", "spheres_closed")}


def _diff(path: tuple, want, got, out: list[str], tol: float = 1e-9) -> None:
    if path[-2:] in _SIM_ONLY or path[-1:] == ("urdf_path",):
        return
    if isinstance(want, dict) and isinstance(got, dict):
        for k in sorted(set(want) | set(got)):
            if k not in want or k not in got:
                out.append(f"{'.'.join(path + (k,))}: present on one side only")
            else:
                _diff(path + (k,), want[k], got[k], out, tol)
    elif isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            out.append(f"{'.'.join(path)}: contract {want}, robot {got}")
        else:
            for i, (a, b) in enumerate(zip(want, got, strict=True)):
                _diff(path + (str(i),), a, b, out, tol)
    elif isinstance(want, (int, float)) and isinstance(got, (int, float)) and not isinstance(want, bool):
        if abs(float(want) - float(got)) > tol:
            out.append(f"{'.'.join(path)}: contract {want}, robot {got}")
    elif want != got:
        out.append(f"{'.'.join(path)}: contract {want}, robot {got}")


def mismatches(contract: Contract, robot_cfg, urdf_path: str, state_keys: list[str] | None = None) -> list[str]:
    """Every way the live robot configuration differs from the contract (empty: none)."""
    from .control_model.command_path import from_robot_config

    out: list[str] = []
    live = from_robot_config(robot_cfg, urdf_path)
    _diff(("command_path",), contract.command_path, command_path_dict(live), out)
    sig = kinematics_signature(urdf_path, live.joint_names, live.ee_link)
    if sig != contract.kinematics_signature:
        out.append(f"kinematics_signature: contract {contract.kinematics_signature}, robot URDF {sig}")
    if abs(robot_cfg.control_period_s - contract.control_period_s) > 1e-9:
        out.append(f"control_period_s: contract {contract.control_period_s}, robot {robot_cfg.control_period_s}")
    goal_time = getattr(robot_cfg, "action_time_s", None) or getattr(robot_cfg, "action_time_from_start_sec", None)
    if goal_time is not None and abs(float(goal_time) - contract.simulated_arm.action_time_s) > 1e-9:
        out.append(f"trajectory goal time: contract {contract.simulated_arm.action_time_s} s, robot {goal_time} s")
    if getattr(robot_cfg, "stream_velocities", False):
        out.append("stream_velocities: the policy was trained against positions-only goals, the robot sends velocities")
    if state_keys is not None and list(state_keys) != contract.observation.state_keys:
        out.append(f"observation.state_keys: contract {contract.observation.state_keys}, robot {list(state_keys)}")
    want_actions = ACTION_KEYS if live.use_gripper else ACTION_KEYS[:3]
    if contract.action_keys != want_actions:
        out.append(f"action_keys: contract {contract.action_keys}, robot {want_actions}")
    cams = getattr(robot_cfg, "cameras", {}) or {}
    for name, spec in contract.observation.cameras.items():
        if name not in cams:
            out.append(f"camera '{name}': in the contract, not configured on the robot")
        elif (cams[name].height, cams[name].width) != (spec.height, spec.width):
            out.append(f"camera '{name}': contract {spec.height}x{spec.width}, robot {cams[name].height}x{cams[name].width}")
    for name in cams:
        if name not in contract.observation.cameras:
            out.append(f"camera '{name}': configured on the robot, not in the contract")
    return out


def require_match(contract: Contract, robot_cfg, urdf_path: str, state_keys: list[str] | None = None,
                  policy_path: str | Path | None = None, accept: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Raise unless the robot matches the contract. ``accept`` names differences the
    operator has decided to run with (the text before the colon, e.g.
    ``command_path.guard.enabled`` on the fake arm, which has no guard); they are
    returned so the caller can log them, and anything else still stops the run."""
    problems = mismatches(contract, robot_cfg, urdf_path, state_keys)
    if policy_path is not None and contract.policy_sha256 and file_sha256(policy_path) != contract.policy_sha256:
        problems.append(f"policy file {policy_path} does not have the contract's sha256")
    accepted = [p for p in problems if p.split(":")[0] in accept]
    problems = [p for p in problems if p not in accepted]
    unused = [a for a in accept if not any(p.split(":")[0] == a for p in accepted)]
    if unused:
        problems.append(f"accept_mismatch names differences that do not exist: {unused}")
    if problems:
        raise ContractMismatch("The robot does not match the policy's contract:\n  " + "\n  ".join(problems))
    return accepted


def contract_for_robot(robot_cfg, urdf_path: str, **fields) -> Contract:
    """A contract whose command path is exactly this robot configuration's (the starting
    point for a training run: train under the limits the arm will run under)."""
    from .control_model.command_path import from_robot_config

    live = from_robot_config(robot_cfg, urdf_path)
    cams = {
        name: CameraSpec(height=c.height, width=c.width, resize=[c.height, c.width])
        for name, c in (getattr(robot_cfg, "cameras", {}) or {}).items()
    }
    fields.setdefault("observation", ObservationSpec(cameras=cams))
    return Contract(
        robot_type=str(getattr(robot_cfg, "type", "gen3_lite_hil")),
        control_period_s=float(robot_cfg.control_period_s),
        action_keys=list(ACTION_KEYS if live.use_gripper else ACTION_KEYS[:3]),
        command_path=command_path_dict(live),
        kinematics_signature=kinematics_signature(urdf_path, live.joint_names, live.ee_link),
        **fields,
    )

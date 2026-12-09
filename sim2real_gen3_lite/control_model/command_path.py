"""Batched torch copy of ``Gen3LiteHil.send_action``: what the arm is told for one policy action.

The real class is stateful, and so is this one. Per environment it keeps

  * the reference the next delta is added to (tool position, joints, held orientation):
    the previous *target*, not the measured tool;
  * the latched gripper target;
  * the last joint target the guard accepted (what a blocked command falls back to).

One call of ``step`` does, in the order of the original:

  1. resync the reference to the measured pose on the first command or after a gap
     longer than ``resync_after_s``;
  2. ``limit_step`` (action clip, step cap, speed cap, lead limit, tool box);
  3. damped-least-squares IK from the reference joints, then the three rejection rules
     (position miss, orientation miss, joint jump); a rejected step holds;
  4. whole-step joint scaling so no joint is commanded further than
     ``0.999 * max_relative_target`` from its measured position;
  5. the guard (a sphere proxy of the mesh guard, see ``GuardProxy``); a blocked command
     is replaced by the last accepted target;
  6. the reference update: after a capped step the reference still advances to the
     intended target; after a block it restarts from what was sent;
  7. the gripper latch (0 close, 1 stay, 2 open).

``tests/test_sim2real_command_path.py`` runs whole command sequences through the real
``Gen3LiteHil`` on a lagging fake arm and through this class, and compares what is sent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch

from .kinematics import ChainKinematics
from .limits import EeLimitValues, StepFlags, limit_step

GRIPPER_CLOSE, GRIPPER_STAY, GRIPPER_OPEN = 0, 1, 2
ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]


@dataclass
class GuardProxy:
    """Sphere stand-in for ``lerobot_backends.ros2.workspace_guard.WorkspaceGuard``.

    The real guard measures mesh distances with hpp-fcl and is not batched. This proxy
    checks, with the same accept-if-not-worse rule:

      * spheres fixed in the tool frame (fingers, gripper body) against the table plane
        and the no-go boxes;
      * the tool frame against the guard box.

    It does not see the elbow, the wrist links or self-collision. ``guard_replay``
    (see docs) replays simulated rollouts through the real guard to measure what the
    proxy misses.
    """

    enabled: bool = True
    plane_z: float = 0.0
    plane_margin: float = 0.005
    workspace_min: list[float] | None = field(default_factory=lambda: [0.13, 0.01, 0.02])
    workspace_max: list[float] | None = field(default_factory=lambda: [0.45, 0.31, 0.50])
    no_go_boxes: list[dict] = field(default_factory=list)  # {"name", "min", "max"}
    no_go_margin: float = 0.02
    # [x, y, z, radius] in the tool frame, gripper open and gripper closed; positions are
    # interpolated on the gripper joint value. Defaults are fitted to the kortex collision
    # meshes by ``sim2real_gen3_lite.control_model.fit_guard_proxy``.
    spheres_open: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0, 0.0, 0.0]])
    spheres_closed: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0, 0.0, 0.0]])
    gripper_open_position: float = 0.0
    gripper_close_position: float = 0.85


@dataclass
class CommandPathConfig:
    """Everything ``Gen3LiteHil.send_action`` reads from its config. Build it with
    ``from_robot_config`` (robot side) or from a contract (training side)."""

    urdf_path: str = ""
    joint_names: list[str] = field(default_factory=lambda: list(ARM_JOINTS))
    ee_link: str = "tool_frame"
    limits: EeLimitValues = field(default_factory=EeLimitValues)
    ik_position_tolerance_m: float = 0.004
    ik_orientation_tolerance_rad: float = 0.03
    ik_max_joint_step_rad: float = 0.2
    max_orientation_offset_rad: float = 0.15
    max_relative_target: float | None = 0.1
    resync_after_s: float = 0.5
    min_joint_positions: list[float] = field(default_factory=lambda: [-2.68, -2.61, -2.61, -2.6, -2.53, -2.6])
    max_joint_positions: list[float] = field(default_factory=lambda: [2.68, 2.61, 2.61, 2.6, 2.53, 2.6])
    # Joint pose whose tool orientation is frozen for the task. None: hold whatever the
    # tool has when control (re)starts.
    reset_joint_positions: list[float] | None = None
    use_gripper: bool = False
    has_gripper: bool = True
    fixed_gripper_position: float | None = None
    gripper_open_position: float = 0.0
    gripper_close_position: float = 0.85
    guard: GuardProxy = field(default_factory=GuardProxy)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CommandPathConfig":
        d = dict(d)
        d["limits"] = EeLimitValues(**d["limits"])
        d["guard"] = GuardProxy(**d["guard"])
        return cls(**d)


def from_robot_config(cfg, urdf_path: str | None = None, guard: GuardProxy | None = None) -> CommandPathConfig:
    """``CommandPathConfig`` from a ``Gen3LiteHilConfig`` (duck-typed: no lerobot import here)."""
    iface = cfg.ros2_interface
    lim = cfg.ee_limits()
    proxy = guard or GuardProxy()
    proxy.enabled = bool(cfg.guard_enabled)
    proxy.plane_z, proxy.plane_margin = float(cfg.plane_z), float(cfg.plane_margin)
    proxy.workspace_min = None if cfg.workspace_min is None else [float(v) for v in cfg.workspace_min]
    proxy.workspace_max = None if cfg.workspace_max is None else [float(v) for v in cfg.workspace_max]
    proxy.no_go_boxes = [{"name": b.name, "min": list(b.min), "max": list(b.max)} for b in cfg.no_go_boxes]
    proxy.no_go_margin = float(cfg.no_go_margin)
    proxy.gripper_open_position = float(iface.gripper_open_position)
    proxy.gripper_close_position = float(iface.gripper_close_position)
    return CommandPathConfig(
        urdf_path=str(urdf_path or cfg.urdf_path or ""),
        joint_names=list(iface.arm_joint_names),
        ee_link=iface.ee_link,
        limits=EeLimitValues(
            step_size_m=lim.step_size_m, max_step_m=lim.max_step_m, max_speed_m_s=lim.max_speed_m_s,
            control_period_s=lim.control_period_s, max_lead_m=lim.max_lead_m,
            box_min=[float(v) for v in lim.box_min], box_max=[float(v) for v in lim.box_max],
        ),
        ik_position_tolerance_m=cfg.ik_position_tolerance_m,
        ik_orientation_tolerance_rad=cfg.ik_orientation_tolerance_rad,
        ik_max_joint_step_rad=cfg.ik_max_joint_step_rad,
        max_orientation_offset_rad=cfg.max_orientation_offset_rad,
        max_relative_target=cfg.max_relative_target,
        resync_after_s=cfg.resync_after_s,
        min_joint_positions=[float(v) for v in iface.min_joint_positions],
        max_joint_positions=[float(v) for v in iface.max_joint_positions],
        reset_joint_positions=None if cfg.reset_joint_positions is None else [float(v) for v in cfg.reset_joint_positions],
        use_gripper=bool(cfg.use_gripper),
        has_gripper=bool(iface.gripper_joint_name),
        fixed_gripper_position=cfg.fixed_gripper_position,
        gripper_open_position=float(iface.gripper_open_position),
        gripper_close_position=float(iface.gripper_close_position),
        guard=proxy,
    )


@dataclass
class CommandOutput:
    joint_command: torch.Tensor  # (B, n) absolute joint targets sent to the controller
    gripper_command: torch.Tensor | None  # (B,) gripper joint target, None when nothing is sent
    applied_action: torch.Tensor  # (B, 3) the action actually applied, normalised units
    target_pos: torch.Tensor  # (B, 3) the new reference tool position
    limit: StepFlags
    resynced: torch.Tensor
    ik_rejected: torch.Tensor
    joint_capped: torch.Tensor
    guard_blocked: torch.Tensor
    gripper_toggled: torch.Tensor  # the command changed what the gripper is asked to do

    def leaning(self) -> torch.Tensor:
        """Commands that pressed on a limit the policy should not lean on (B,) bool:
        box-clipped, rejected by IK, or blocked by the guard."""
        return self.limit.box_clipped | self.ik_rejected | self.guard_blocked


class CommandPath:
    def __init__(
        self,
        cfg: CommandPathConfig,
        num_envs: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        kinematics: ChainKinematics | None = None,
    ):
        self.cfg, self.num_envs = cfg, num_envs
        self.device, self.dtype = torch.device(device), dtype
        self.kin = kinematics or ChainKinematics(cfg.urdf_path, cfg.joint_names, cfg.ee_link, device, dtype)
        n = self.kin.n
        t = lambda v: torch.as_tensor(v, device=self.device, dtype=dtype)  # noqa: E731
        self._q_lo, self._q_hi = t(cfg.min_joint_positions), t(cfg.max_joint_positions)
        self.box_min = t(cfg.limits.box_min).expand(num_envs, 3).clone()
        self.box_max = t(cfg.limits.box_max).expand(num_envs, 3).clone()

        self.ref_pos = torch.zeros(num_envs, 3, device=self.device, dtype=dtype)
        self.ref_joints = torch.zeros(num_envs, n, device=self.device, dtype=dtype)
        self.ref_rot = torch.eye(3, device=self.device, dtype=dtype).repeat(num_envs, 1, 1)
        self.has_ref = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.gripper_target = torch.zeros(num_envs, device=self.device, dtype=dtype)
        self.has_gripper_target = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.asked_closed = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.held_arm = torch.zeros(num_envs, n, device=self.device, dtype=dtype)
        self.has_held = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

        self.frozen_rot: torch.Tensor | None = None
        if cfg.reset_joint_positions is not None:
            self.freeze_orientation_at(t(cfg.reset_joint_positions))

        g = cfg.guard
        self._spheres_open, self._spheres_closed = t(g.spheres_open), t(g.spheres_closed)
        self._no_go_lo = t([b["min"] for b in g.no_go_boxes]).reshape(-1, 3)
        self._no_go_hi = t([b["max"] for b in g.no_go_boxes]).reshape(-1, 3)
        self._ws_lo = None if g.workspace_min is None else t(g.workspace_min)
        self._ws_hi = None if g.workspace_max is None else t(g.workspace_max)

    # ------------------------------------------------------------------ state

    def freeze_orientation_at(self, joints: torch.Tensor | None) -> None:
        """Freeze the tool orientation at that of this joint pose ((n,) or (B, n)); None unfreezes."""
        if joints is None:
            self.frozen_rot = None
        else:
            j = joints.to(self.device, self.dtype).reshape(-1, self.kin.n)
            self.frozen_rot = self.kin.fk(j)[1].expand(self.num_envs, 3, 3).clone()
        self.reset()

    def set_tool_box(self, box_min: torch.Tensor, box_max: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self.box_min[idx], self.box_max[idx] = box_min.to(self.device, self.dtype), box_max.to(self.device, self.dtype)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Invalidate the reference, as ``go_home`` / ``hold`` / a watchdog trip do."""
        idx = slice(None) if env_ids is None else env_ids
        self.has_ref[idx] = False
        self.has_gripper_target[idx] = False
        self.has_held[idx] = False

    # ------------------------------------------------------------------ guard

    def _violation(self, joints: torch.Tensor, gripper: torch.Tensor) -> torch.Tensor:
        """Metres by which a configuration exceeds the proxy's margins and box (B,)."""
        g = self.cfg.guard
        pos, rot = self.kin.fk(joints)
        frac = ((gripper - g.gripper_open_position) / (g.gripper_close_position - g.gripper_open_position)).clamp(0.0, 1.0)
        spheres = self._spheres_open + frac.view(-1, 1, 1) * (self._spheres_closed - self._spheres_open)  # (B, S, 4)
        centres = pos.unsqueeze(1) + (rot.unsqueeze(1) @ spheres[..., :3].unsqueeze(-1)).squeeze(-1)
        radius = spheres[..., 3]
        clearance = centres[..., 2] - radius - g.plane_z
        violation = (g.plane_margin - clearance.amin(dim=1)).clamp_min(0.0)
        if self._no_go_lo.numel():
            d = torch.maximum(self._no_go_lo - centres.unsqueeze(2), centres.unsqueeze(2) - self._no_go_hi).clamp_min(0.0)
            dist = torch.linalg.norm(d, dim=-1) - radius.unsqueeze(-1)  # (B, S, boxes)
            violation = violation + (g.no_go_margin - dist.amin(dim=(1, 2))).clamp_min(0.0)
        if self._ws_lo is not None:
            out = (self._ws_lo - pos).clamp_min(0.0) + (pos - self._ws_hi).clamp_min(0.0)
            violation = violation + out.sum(dim=-1)
        return violation

    # ------------------------------------------------------------------ one command

    def step(
        self,
        action_xyz: torch.Tensor,
        gripper_action: torch.Tensor | None,
        measured_joints: torch.Tensor,
        measured_gripper: torch.Tensor | None = None,
        dt: torch.Tensor | float | None = None,
    ) -> CommandOutput:
        """One policy action per environment.

        ``action_xyz`` (B, 3) in [-1, 1]; ``gripper_action`` (B,) with 0 close, 1 stay,
        2 open (None: stay); ``measured_joints`` (B, n); ``measured_gripper`` (B,) gripper
        joint value; ``dt`` seconds since the previous command ((B,), a float, or None
        for one control period).
        """
        cfg, b = self.cfg, self.num_envs
        arm = measured_joints.to(self.device, self.dtype)
        grip_meas = torch.zeros(b, device=self.device, dtype=self.dtype) if measured_gripper is None else measured_gripper
        if dt is None:
            dt = cfg.limits.control_period_s
        dt = torch.as_tensor(dt, device=self.device, dtype=self.dtype).expand(b).clone()
        measured_pos, measured_rot = self.kin.fk(arm)

        # 1. resync
        resync = ~self.has_ref | (dt > cfg.resync_after_s)
        hold_rot = measured_rot
        if self.frozen_rot is not None:
            cos = ((self.frozen_rot.transpose(1, 2) @ measured_rot).diagonal(dim1=1, dim2=2).sum(-1) - 1.0) / 2.0
            off = torch.acos(cos.clamp(-1.0, 1.0))
            hold_rot = torch.where((off <= cfg.max_orientation_offset_rad).view(-1, 1, 1), self.frozen_rot, measured_rot)
        ref_pos = torch.where(resync.unsqueeze(-1), measured_pos, self.ref_pos)
        ref_joints = torch.where(resync.unsqueeze(-1), arm, self.ref_joints)
        ref_rot = torch.where(resync.view(-1, 1, 1), hold_rot, self.ref_rot)
        has_grip_target = self.has_gripper_target & ~resync
        dt = torch.where(resync, torch.full_like(dt, float("nan")), dt)

        # 2. limits
        target_pos, flags = limit_step(action_xyz.to(self.device, self.dtype), ref_pos, measured_pos, cfg.limits, dt,
                                       self.box_min, self.box_max)

        # 3. IK and its rejection rules
        joints, pos_err, rot_err = self.kin.ik(ref_joints, target_pos, ref_rot, lower=self._q_lo, upper=self._q_hi)
        jump = (joints - ref_joints).abs().amax(dim=-1)
        rejected = (
            (pos_err > cfg.ik_position_tolerance_m)
            | (rot_err > cfg.ik_orientation_tolerance_rad)
            | (jump > cfg.ik_max_joint_step_rad)
        )
        joints = torch.where(rejected.unsqueeze(-1), ref_joints, joints)
        target_pos = torch.where(rejected.unsqueeze(-1), ref_pos, target_pos)

        # 4. whole-step joint scaling against the measured pose
        command = joints
        joint_capped = torch.zeros(b, dtype=torch.bool, device=self.device)
        if cfg.max_relative_target is not None:
            farthest = (command - arm).abs().amax(dim=-1)
            cap = 0.999 * float(cfg.max_relative_target)
            joint_capped = farthest > cap
            scale = torch.where(joint_capped, cap / farthest.clamp_min(1e-30), torch.ones_like(farthest))
            command = arm + (command - arm) * scale.unsqueeze(-1)
            # the parent class's per-joint clamp (a no-op after the scaling above)
            mrt = float(cfg.max_relative_target)
            command = torch.minimum(torch.maximum(command, arm - mrt), arm + mrt)

        # 7. gripper latch (computed here because the guard evaluates the commanded gripper)
        gripper_command, toggled = self._gripper(gripper_action, grip_meas, has_grip_target)

        # 5. guard
        blocked = torch.zeros(b, dtype=torch.bool, device=self.device)
        if cfg.guard.enabled:
            clamped = torch.minimum(torch.maximum(command, self._q_lo), self._q_hi)
            grip_eval = grip_meas if gripper_command is None else gripper_command
            violation = self._violation(clamped, grip_eval)
            current = self._violation(arm, grip_meas)
            blocked = (violation > 0) & (violation >= current - 1e-6)
            hold = torch.where(self.has_held.unsqueeze(-1), self.held_arm, arm)
            command = torch.where(blocked.unsqueeze(-1), hold, command)
            self.held_arm = torch.where(blocked.unsqueeze(-1), self.held_arm, clamped)
            self.has_held = self.has_held | ~blocked

        # 6. reference update
        sent_pos = self.kin.fk(command)[0]
        new_ref_pos = torch.where(blocked.unsqueeze(-1), sent_pos, target_pos)
        new_ref_joints = torch.where(blocked.unsqueeze(-1), command, joints)
        applied = (new_ref_pos - ref_pos) / cfg.limits.step_size_m
        self.ref_pos, self.ref_joints, self.ref_rot = new_ref_pos, new_ref_joints, ref_rot
        self.has_ref = torch.ones_like(self.has_ref)

        return CommandOutput(
            joint_command=command, gripper_command=gripper_command, applied_action=applied, target_pos=new_ref_pos,
            limit=flags, resynced=resync, ik_rejected=rejected, joint_capped=joint_capped, guard_blocked=blocked,
            gripper_toggled=toggled,
        )

    def _gripper(self, gripper_action, measured, has_target) -> tuple[torch.Tensor | None, torch.Tensor]:
        cfg = self.cfg
        none = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if not cfg.has_gripper:
            return None, none
        if not cfg.use_gripper:
            if cfg.fixed_gripper_position is None:
                return None, none
            return torch.full((self.num_envs,), float(cfg.fixed_gripper_position), device=self.device, dtype=self.dtype), none
        target = torch.where(has_target, self.gripper_target, measured)
        # Toggle bookkeeping as hilserl_gen3_lite.env: what the gripper was last asked to
        # do, starting from what is measured; holding "close" while the fingers travel is
        # one toggle.
        half = 0.5 * (cfg.gripper_open_position + cfg.gripper_close_position)
        asked_closed = torch.where(has_target, self.asked_closed, measured > half)
        toggled = none
        new = target
        if gripper_action is not None:
            g = gripper_action.to(self.device, self.dtype)
            g = torch.where(torch.isfinite(g), torch.round(g), torch.full_like(g, float(GRIPPER_STAY)))
            close, open_ = g <= GRIPPER_CLOSE, g >= GRIPPER_OPEN
            new = torch.where(close, torch.full_like(target, cfg.gripper_close_position), target)
            new = torch.where(open_, torch.full_like(target, cfg.gripper_open_position), new)
            toggled = (close & ~asked_closed) | (open_ & asked_closed)
            asked_closed = torch.where(close, torch.ones_like(close), torch.where(open_, torch.zeros_like(close), asked_closed))
        self.asked_closed = asked_closed
        self.gripper_target = new
        self.has_gripper_target = torch.ones_like(self.has_gripper_target)
        return new, toggled

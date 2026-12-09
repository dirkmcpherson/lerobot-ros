"""The policy's action in simulation: the same path a command takes on the real arm.

``EeDeltaAction`` takes the policy's four numbers (x, y, z in action units and a gripper
value) once per control period, runs ``sim2real_gen3_lite.control_model.CommandPath``
(limits, IK, joint cap, guard proxy: a line-for-line port of ``Gen3LiteHil.send_action``)
to get a joint command, hands it to the emulated trajectory controller, and on every
physics step sets the joint position targets from that controller's desired state,
optionally delayed. The MuJoCo position actuators stand for the arm's own joint loop.

The gripper value is continuous for the learner and thresholded here into the real
command: below ``-gripper_threshold`` close, above ``+gripper_threshold`` open, else
stay. An exported policy outputs the real code (0, 1, 2) instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from sim2real_gen3_lite.control_model import (
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    GRIPPER_STAY,
    CommandOutput,
    CommandPath,
    CommandPathConfig,
    TrajectoryConfig,
    TrajectoryController,
)

from . import assets

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class EeDeltaActionCfg(ActionTermCfg):
    command: CommandPathConfig
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    # Delay between the controller's desired state and the joint loop's target, drawn per
    # environment at reset (seconds). System identification sets the range.
    delay_range_s: tuple[float, float] = (0.0, 0.0)
    # Time between commands as the robot's speed limit sees it, drawn per step around the
    # control period (seconds). On the real arm a command sent early is shortened.
    period_jitter_s: float = 0.0
    gripper_threshold: float = 0.33

    def build(self, env: ManagerBasedRlEnv) -> EeDeltaAction:
        return EeDeltaAction(self, env)


class EeDeltaAction(ActionTerm):
    cfg: EeDeltaActionCfg

    def __init__(self, cfg: EeDeltaActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        n, dev = self.num_envs, self.device
        self._arm_ids = torch.tensor(self._entity.find_joints(assets.ARM_JOINTS, preserve_order=True)[0], device=dev)
        self._finger_ids = torch.tensor(self._entity.find_joints(assets.FINGER_JOINTS, preserve_order=True)[0], device=dev)
        self.path = CommandPath(cfg.command, n, device=dev, dtype=torch.float32)
        self.traj = TrajectoryController(cfg.trajectory, n, len(assets.ARM_JOINTS), device=dev, dtype=torch.float32)
        self._physics_dt = env.cfg.sim.mujoco.timestep
        self._period = cfg.command.limits.control_period_s
        max_delay = int(round(cfg.delay_range_s[1] / self._physics_dt))
        self._buf = torch.zeros(max_delay + 1, n, len(assets.ARM_JOINTS), device=dev)  # newest first
        self._delay_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self._raw = torch.zeros(n, 4, device=dev)
        self._needs_sync = torch.ones(n, dtype=torch.bool, device=dev)
        self.gripper_command = torch.full((n,), cfg.command.gripper_open_position, device=dev)  # driver units
        self.gripper_code = torch.full((n,), float(GRIPPER_STAY), device=dev)
        self._applied = torch.zeros(n, 3, device=dev)
        self._start_closed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last: CommandOutput | None = None

    # ------------------------------------------------------------------ what other terms read

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def arm_joints(self) -> torch.Tensor:
        return self._entity.data.joint_pos[:, self._arm_ids]

    def gripper_position(self) -> torch.Tensor:
        """Measured gripper joint in the driver's convention (0 open .. 0.85 closed)."""
        return assets.GRIPPER_MODEL_OPEN - self._entity.data.joint_pos[:, self._finger_ids[0]]

    def applied_action(self) -> torch.Tensor:
        """The previous step's applied x, y, z; zero at the start of an episode, as on the robot."""
        return self._applied

    def start_closed(self, env_ids: torch.Tensor, value: bool = True) -> None:
        """These environments were reset into a state that holds the cylinder: their
        gripper starts latched closed. (The command path starts an episode with the
        gripper target at the measured position, which squeezes nothing.)"""
        self._start_closed[env_ids] = value

    # ------------------------------------------------------------------ ActionTerm

    def _sync(self) -> None:
        """Environments just reset: the controller holds the arm where the reset put it."""
        ids = self._needs_sync.nonzero().squeeze(-1)
        if len(ids) == 0:
            return
        q = self.arm_joints()[ids]
        self.traj.reset(q, ids)
        self._buf[:, ids] = q
        lo, hi = self.cfg.delay_range_s
        delay = lo + (hi - lo) * torch.rand(len(ids), device=self.device)
        self._delay_steps[ids] = torch.round(delay / self._physics_dt).long()
        self.gripper_command[ids] = self._gripper_for_path()[ids].clamp(
            self.cfg.command.gripper_open_position, self.cfg.command.gripper_close_position)
        self._needs_sync[ids] = False

    def _gripper_for_path(self) -> torch.Tensor:
        grip = self.gripper_position()
        return torch.where(self._start_closed, torch.full_like(grip, self.cfg.command.gripper_close_position), grip)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions
        self._sync()
        thr = self.cfg.gripper_threshold
        g = actions[:, 3]
        code = torch.full_like(g, float(GRIPPER_STAY))
        code = torch.where(g < -thr, torch.full_like(g, float(GRIPPER_CLOSE)), code)
        code = torch.where(g > thr, torch.full_like(g, float(GRIPPER_OPEN)), code)
        self.gripper_code = code
        dt: torch.Tensor | float = self._period
        if self.cfg.period_jitter_s > 0:
            dt = self._period + self.cfg.period_jitter_s * (2 * torch.rand(self.num_envs, device=self.device) - 1)
        q = self.arm_joints()
        self.last = self.path.step(actions[:, :3], code, q, self._gripper_for_path(), dt)
        self._start_closed[:] = False
        self._applied = self.last.applied_action.clone()
        self.traj.set_goal(self.last.joint_command, q, self._entity.data.joint_vel[:, self._arm_ids])
        if self.last.gripper_command is not None:
            self.gripper_command = self.last.gripper_command

    def apply_actions(self) -> None:
        desired, _ = self.traj.advance(self._physics_dt)
        self._buf = torch.roll(self._buf, 1, dims=0)
        self._buf[0] = desired
        target = self._buf[self._delay_steps, torch.arange(self.num_envs, device=self.device)]
        self._entity.set_joint_position_target(target, joint_ids=self._arm_ids)
        fingers = torch.stack(assets.driver_to_model_gripper(self.gripper_command), dim=-1)
        self._entity.set_joint_position_target(fingers, joint_ids=self._finger_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids if env_ids is not None else slice(None)]
        self._raw[env_ids] = 0.0
        self._applied[env_ids] = 0.0  # the runner starts an episode with no previous action...
        self.gripper_code[env_ids] = float(GRIPPER_STAY)  # ...and "stay" as the previous gripper command
        self.path.reset(env_ids)
        self._needs_sync[env_ids] = True

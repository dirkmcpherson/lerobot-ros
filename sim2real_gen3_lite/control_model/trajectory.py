"""What happens to a joint command after ``Gen3LiteHil`` sends it: the trajectory
controller, then the arm's own position loop. Batched torch, parameterized, because the
real values are not known until they are measured (plan, gate G3).

``TrajectoryController`` models ``joint_trajectory_controller`` receiving a one-point
goal (positions only) due ``action_time_s`` after it arrives, each goal preempting the
last. Two things about it differ between configurations of the real driver:

  * where the new segment starts: the previous *desired* state
    (``interpolate_from_desired_state: true``, the repo's streaming yaml, and what the
    Genesis backend does) or the *measured* state (the stock kortex yaml);
  * the interpolation: ``linear`` (a positions-only point) or ``cubic`` with zero end
    velocity (the controller fills in a zero final velocity).

``ActuatorModel`` is the arm following that desired position: a pure delay and a
critically-dampable second-order response per joint, with an optional speed limit.

``ArmSim`` chains ``CommandPath`` -> ``TrajectoryController`` -> ``ActuatorModel`` into a
contact-free simulation of the arm under the policy's actions. System identification
fits it to recordings; the tests use it; the training simulator applies the same
controller and actuator in front of its own physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .command_path import CommandOutput, CommandPath, CommandPathConfig

START_MODES = ("desired", "measured")
INTERPOLATIONS = ("linear", "cubic")


@dataclass
class TrajectoryConfig:
    action_time_s: float = 0.2
    start: str = "desired"
    interpolation: str = "linear"

    def __post_init__(self):
        if self.start not in START_MODES or self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"start must be one of {START_MODES}, interpolation one of {INTERPOLATIONS}")


class TrajectoryController:
    def __init__(self, cfg: TrajectoryConfig, num_envs: int, num_joints: int, device="cpu", dtype=torch.float32):
        self.cfg = cfg
        z = lambda *s: torch.zeros(*s, device=device, dtype=dtype)  # noqa: E731
        self.start_q, self.start_v, self.goal_q = z(num_envs, num_joints), z(num_envs, num_joints), z(num_envs, num_joints)
        self.t = z(num_envs)  # seconds since the current goal arrived
        self.des_q, self.des_v = z(num_envs, num_joints), z(num_envs, num_joints)

    def reset(self, q: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """Hold ``q``: no goal pending."""
        idx = slice(None) if env_ids is None else env_ids
        self.start_q[idx] = self.goal_q[idx] = self.des_q[idx] = q
        self.start_v[idx] = self.des_v[idx] = 0.0
        self.t[idx] = self.cfg.action_time_s

    def set_goal(self, goal_q: torch.Tensor, measured_q: torch.Tensor, measured_v: torch.Tensor | None = None,
                 mask: torch.Tensor | None = None) -> None:
        """A new one-point goal arrives (for the environments in ``mask``; default all)."""
        if self.cfg.start == "desired":
            q0, v0 = self.des_q, self.des_v
        else:
            q0, v0 = measured_q, torch.zeros_like(measured_q) if measured_v is None else measured_v
        if mask is None:
            self.start_q, self.start_v, self.goal_q = q0.clone(), v0.clone(), goal_q.clone()
            self.t = torch.zeros_like(self.t)
        else:
            m = mask.unsqueeze(-1)
            self.start_q = torch.where(m, q0, self.start_q)
            self.start_v = torch.where(m, v0, self.start_v)
            self.goal_q = torch.where(m, goal_q, self.goal_q)
            self.t = torch.where(mask, torch.zeros_like(self.t), self.t)

    def advance(self, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance time by ``dt`` and return the desired joint positions and velocities."""
        dur = self.cfg.action_time_s
        self.t = self.t + dt
        s = (self.t / dur).clamp(0.0, 1.0).unsqueeze(-1) if dur > 0 else torch.ones_like(self.t).unsqueeze(-1)
        d = self.goal_q - self.start_q
        if self.cfg.interpolation == "linear" or dur <= 0:
            self.des_q = self.start_q + d * s
            self.des_v = torch.where(s < 1.0, d / max(dur, 1e-9), torch.zeros_like(d))
        else:  # cubic Hermite, start velocity v0, end velocity 0
            v0 = self.start_v * dur
            h00, h10, h01 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2
            self.des_q = h00 * self.start_q + h10 * v0 + h01 * self.goal_q
            dh00, dh10, dh01 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s
            self.des_v = (dh00 * self.start_q + dh10 * v0 + dh01 * self.goal_q) / dur
        return self.des_q, self.des_v


@dataclass
class ActuatorConfig:
    """Per-joint response to the desired position. Scalars apply to every joint."""

    delay_s: float | list[float] = 0.0
    natural_freq_hz: float | list[float] = 8.0
    damping_ratio: float | list[float] = 1.0
    max_velocity: float | list[float] | None = None  # rad/s


class ActuatorModel:
    """q'' = w^2 (u(t - delay) - q) - 2 zeta w q', integrated semi-implicitly at ``dt``."""

    def __init__(self, cfg: ActuatorConfig, num_envs: int, num_joints: int, dt: float, device="cpu", dtype=torch.float32):
        self.cfg, self.dt = cfg, dt
        self.device, self.dtype = torch.device(device), dtype
        self.num_envs, self.num_joints = num_envs, num_joints
        self.q = torch.zeros(num_envs, num_joints, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.q)
        self.set_parameters(cfg.delay_s, cfg.natural_freq_hz, cfg.damping_ratio, cfg.max_velocity)

    def _per_joint(self, v) -> torch.Tensor:
        return torch.as_tensor(v, device=self.device, dtype=self.dtype).expand(self.num_envs, self.num_joints).clone()

    def set_parameters(self, delay_s, natural_freq_hz, damping_ratio, max_velocity=None) -> None:
        """Scalars, (n,) or (B, n) tensors: per-environment values are how the training
        simulator randomizes around the identified ones."""
        self.delay = self._per_joint(delay_s)
        self.omega = 2.0 * torch.pi * self._per_joint(natural_freq_hz)
        self.zeta = self._per_joint(damping_ratio)
        self.vmax = None if max_velocity is None else self._per_joint(max_velocity)
        steps = int(torch.ceil(self.delay.max() / self.dt).item()) + 2
        self._buf = torch.zeros(steps, self.num_envs, self.num_joints, device=self.device, dtype=self.dtype)
        self._buf[:] = self.q

    def reset(self, q: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        self.q[idx] = q
        self.v[idx] = 0.0
        self._buf[:, idx] = q

    def step(self, desired_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # newest first; a fractional delay interpolates between two buffered samples
        self._buf = torch.roll(self._buf, 1, dims=0)
        self._buf[0] = desired_q
        k = self.delay / self.dt
        k0 = torch.floor(k).long().clamp(0, self._buf.shape[0] - 2)
        frac = (k - k0).clamp(0.0, 1.0)
        a = torch.gather(self._buf, 0, k0.unsqueeze(0)).squeeze(0)
        b = torch.gather(self._buf, 0, (k0 + 1).unsqueeze(0)).squeeze(0)
        u = a + frac * (b - a)
        # semi-implicit Euler, implicit in the damping term: stable for stiff joints
        acc = self.omega**2 * (u - self.q)
        self.v = (self.v + self.dt * acc) / (1.0 + 2.0 * self.zeta * self.omega * self.dt)
        if self.vmax is not None:
            self.v = torch.maximum(torch.minimum(self.v, self.vmax), -self.vmax)
        self.q = self.q + self.dt * self.v
        return self.q, self.v


@dataclass
class ArmSimConfig:
    command: CommandPathConfig = field(default_factory=CommandPathConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    actuator: ActuatorConfig = field(default_factory=ActuatorConfig)
    physics_dt: float = 0.005
    # Gripper: the measured finger joint moves towards its target at this speed (joint
    # units per second; 0.85 / 1.4 s is the Gazebo closing time).
    gripper_speed: float = 0.6
    # Whether the measured joint velocity is reported (the Gen3 Lite driver has reported
    # zeros); matters only for trajectory start "measured" with cubic interpolation.
    report_joint_velocity: bool = False


class ArmSim:
    """Contact-free arm: policy action -> command path -> trajectory -> actuator."""

    def __init__(self, cfg: ArmSimConfig, num_envs: int, device="cpu", dtype=torch.float32):
        self.cfg, self.num_envs = cfg, num_envs
        self.path = CommandPath(cfg.command, num_envs, device, dtype)
        n = self.path.kin.n
        self.substeps = max(1, round(cfg.command.limits.control_period_s / cfg.physics_dt))
        self.traj = TrajectoryController(cfg.trajectory, num_envs, n, device, dtype)
        self.act = ActuatorModel(cfg.actuator, num_envs, n, cfg.physics_dt, device, dtype)
        self.gripper = torch.full((num_envs,), cfg.command.gripper_open_position, device=device, dtype=dtype)
        self._gripper_goal = self.gripper.clone()

    @property
    def q(self) -> torch.Tensor:
        return self.act.q

    def reset(self, q: torch.Tensor, env_ids: torch.Tensor | None = None, gripper: float | None = None) -> None:
        q = q.to(self.act.q.device, self.act.q.dtype)
        self.act.reset(q, env_ids)
        self.traj.reset(q, env_ids)
        self.path.reset(env_ids)
        idx = slice(None) if env_ids is None else env_ids
        g = self.cfg.command.gripper_open_position if gripper is None else gripper
        self.gripper[idx] = g
        self._gripper_goal[idx] = g

    def tool_position(self) -> torch.Tensor:
        return self.path.kin.fk(self.act.q)[0]

    def step(self, action_xyz: torch.Tensor, gripper_action: torch.Tensor | None = None,
             dt: torch.Tensor | float | None = None) -> CommandOutput:
        """One control period: send the action, then run the arm for ``substeps``."""
        out = self.path.step(action_xyz, gripper_action, self.act.q, self.gripper, dt)
        v = self.act.v if self.cfg.report_joint_velocity else None
        self.traj.set_goal(out.joint_command, self.act.q, v)
        if out.gripper_command is not None:
            self._gripper_goal = out.gripper_command
        for _ in range(self.substeps):
            des_q, _ = self.traj.advance(self.cfg.physics_dt)
            self.act.step(des_q)
            step = self.cfg.gripper_speed * self.cfg.physics_dt
            self.gripper = self.gripper + (self._gripper_goal - self.gripper).clamp(-step, step)
        return out

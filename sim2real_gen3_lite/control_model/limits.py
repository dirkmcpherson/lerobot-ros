"""Batched torch copy of ``lerobot_robot_ros.ee_delta.limit_step``.

Same order as the original: action clip, per-step length cap, speed limit, lead limit
against the measured tool position, tool box (widened to the reference on any axis where
the reference is already outside).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class EeLimitValues:
    """The numbers of ``ee_delta.EeLimits`` (kept separate so this module needs no lerobot)."""

    step_size_m: float = 0.01
    max_step_m: float = 0.01
    max_speed_m_s: float = 0.1
    control_period_s: float = 0.1
    max_lead_m: float = 0.03
    box_min: list[float] = field(default_factory=lambda: [0.15, 0.03, 0.04])
    box_max: list[float] = field(default_factory=lambda: [0.43, 0.29, 0.40])


@dataclass
class StepFlags:
    """What the limiter did, per environment (bool tensors of shape (B,))."""

    action_clipped: torch.Tensor
    step_clipped: torch.Tensor
    lead_clipped: torch.Tensor
    box_clipped: torch.Tensor

    @property
    def any_clipped(self) -> torch.Tensor:
        return self.action_clipped | self.step_clipped | self.lead_clipped | self.box_clipped


def _cap_norm(v: torch.Tensor, cap: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = torch.sqrt((v * v).sum(dim=-1))
    over = n > cap
    scale = torch.where(over, cap / n.clamp_min(1e-30), torch.ones_like(n))
    return v * scale.unsqueeze(-1), over


def limit_step(
    action_xyz: torch.Tensor,
    reference_pos: torch.Tensor,
    measured_pos: torch.Tensor,
    limits: EeLimitValues,
    dt_since_last_command: torch.Tensor | None = None,
    box_min: torch.Tensor | None = None,
    box_max: torch.Tensor | None = None,
) -> tuple[torch.Tensor, StepFlags]:
    """Target tool positions (B, 3) and flags for a batch of normalised xyz actions.

    ``dt_since_last_command`` is (B,) seconds; NaN (or None for all) means "no previous
    command", which allows a full control period's step, as the original's ``None``.
    ``box_min`` / ``box_max`` override the limits' box per environment ((B, 3) or (3,)).
    """
    if not bool(torch.isfinite(action_xyz).all()):
        raise ValueError("Non-finite action")
    a = action_xyz
    clipped = a.clamp(-1.0, 1.0)
    requested = clipped * limits.step_size_m
    action_clipped = (clipped != a).any(dim=-1)

    period = torch.full(a.shape[:1], limits.control_period_s, device=a.device, dtype=a.dtype)
    if dt_since_last_command is None:
        dt = period
    else:
        dt = torch.where(torch.isnan(dt_since_last_command), period, dt_since_last_command.clamp(0.0, limits.control_period_s))
    cap = torch.minimum(torch.full_like(dt, limits.max_step_m), limits.max_speed_m_s * dt)

    delta, step_clipped = _cap_norm(requested, cap)
    target = reference_pos + delta

    lead, lead_clipped = _cap_norm(target - measured_pos, torch.full_like(dt, limits.max_lead_m))
    target = measured_pos + lead

    lo = torch.as_tensor(limits.box_min, device=a.device, dtype=a.dtype) if box_min is None else box_min
    hi = torch.as_tensor(limits.box_max, device=a.device, dtype=a.dtype) if box_max is None else box_max
    lo = torch.minimum(lo.expand_as(reference_pos), reference_pos)
    hi = torch.maximum(hi.expand_as(reference_pos), reference_pos)
    boxed = torch.minimum(torch.maximum(target, lo), hi)
    box_clipped = (boxed != target).any(dim=-1)
    return boxed, StepFlags(action_clipped, step_clipped, lead_clipped, box_clipped)

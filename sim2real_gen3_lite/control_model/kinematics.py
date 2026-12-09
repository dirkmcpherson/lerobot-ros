"""Batched torch kinematics for a serial arm, matching ``lerobot_robot_ros.ee_delta.ArmKinematics``.

``ChainKinematics`` reads the same URDF the robot class uses and reproduces, for a batch
of environments, the pinocchio forward kinematics and the damped-least-squares inverse
kinematics of ``ArmKinematics.ik`` step for step: same Jacobian frame
(LOCAL_WORLD_ALIGNED), same weights, damping, per-iteration step cap, joint-limit clip
and early exit. ``tests/test_sim2real_kinematics.py`` holds it to the pinocchio original.

Only torch and the standard library are imported, so the training environment (mjlab)
can use this module without lerobot, ROS or pinocchio.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import torch


def _rpy_matrix(rpy: list[float]) -> torch.Tensor:
    r, p, y = (torch.tensor(v, dtype=torch.float64) for v in rpy)
    cr, sr, cp, sp, cy, sy = torch.cos(r), torch.sin(r), torch.cos(p), torch.sin(p), torch.cos(y), torch.sin(y)
    return torch.stack(
        [
            torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr]),
            torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr]),
            torch.stack([-sp, cp * sr, cp * cr]),
        ]
    )


def _floats(text: str | None, default: list[float]) -> list[float]:
    return default if text is None else [float(v) for v in text.split()]


def axis_angle_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) about a fixed unit ``axis`` (3,) by ``angle`` (...)."""
    x, y, z = axis[0], axis[1], axis[2]
    c, s = torch.cos(angle), torch.sin(angle)
    t = 1.0 - c
    row0 = torch.stack([t * x * x + c, t * x * y - s * z, t * x * z + s * y], dim=-1)
    row1 = torch.stack([t * x * y + s * z, t * y * y + c, t * y * z - s * x], dim=-1)
    row2 = torch.stack([t * x * z - s * y, t * y * z + s * x, t * z * z + c], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def log3(rot: torch.Tensor) -> torch.Tensor:
    """Rotation vectors (..., 3) of rotation matrices (..., 3, 3), as ``pinocchio.log3``.

    The angle comes from atan2(sin, cos), which keeps small angles accurate in float32
    (acos of a trace near 3 does not).
    """
    vee = torch.stack(
        [rot[..., 2, 1] - rot[..., 1, 2], rot[..., 0, 2] - rot[..., 2, 0], rot[..., 1, 0] - rot[..., 0, 1]], dim=-1
    )
    sin = 0.5 * torch.linalg.norm(vee, dim=-1)
    cos = 0.5 * (rot[..., 0, 0] + rot[..., 1, 1] + rot[..., 2, 2] - 1.0)
    theta = torch.atan2(sin, cos)
    eps = 1e-6 if rot.dtype == torch.float32 else 1e-10
    small = sin < eps
    # theta / (2 sin theta) -> 1/2 as theta -> 0
    scale = torch.where(small, 0.5 + theta * theta / 12.0, theta / (2.0 * torch.where(small, torch.ones_like(sin), sin)))
    out = vee * scale.unsqueeze(-1)
    near_pi = small & (cos < 0)
    if bool(near_pi.any()):
        # Rotation by ~pi: the skew part vanishes; take the axis from the symmetric part.
        diag = torch.stack([rot[..., 0, 0], rot[..., 1, 1], rot[..., 2, 2]], dim=-1)
        axis = torch.sqrt(torch.clamp((diag + 1.0) / 2.0, min=0.0))
        k = torch.argmax(axis, dim=-1, keepdim=True)
        col = torch.gather(rot + rot.transpose(-1, -2), -1, k.unsqueeze(-2).expand(*rot.shape[:-2], 3, 1)).squeeze(-1)
        sign = torch.where(col >= 0, torch.ones_like(col), -torch.ones_like(col))
        axis = axis * sign
        out = torch.where(near_pi.unsqueeze(-1), axis * theta.unsqueeze(-1), out)
    return out


class ChainKinematics:
    """Forward and inverse kinematics of the joints between a URDF's root and ``frame``.

    ``joint_names`` must be exactly the moving joints on that path, base to tip, each a
    single-axis revolute or continuous joint (the Gen3 Lite's six arm joints).
    """

    def __init__(
        self,
        urdf_path: str,
        joint_names: list[str],
        frame: str = "tool_frame",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        root = ET.parse(urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        if frame not in by_child:
            raise ValueError(f"Frame {frame} not in {urdf_path}")
        path, link = [], frame
        while link in by_child:
            joint = by_child[link]
            path.append(joint)
            link = joint.find("parent").get("link")
        path.reverse()

        moving = [j.get("name") for j in path if j.get("type") in ("revolute", "continuous")]
        if moving != list(joint_names):
            raise ValueError(f"Moving joints from the root to {frame} are {moving}, expected {list(joint_names)}")
        if any(j.get("type") not in ("revolute", "continuous", "fixed") for j in path):
            raise ValueError("Only revolute, continuous and fixed joints are supported")

        # The chain is: for each moving joint k, a fixed transform pre[k] (everything since
        # the previous moving joint, including this joint's origin), then a rotation about
        # axis[k]; and a final fixed transform to the frame.
        pre, axes, lower, upper = [], [], [], []
        acc = torch.eye(4, dtype=torch.float64)
        for j in path:
            origin = j.find("origin")
            t = torch.eye(4, dtype=torch.float64)
            if origin is not None:
                t[:3, :3] = _rpy_matrix(_floats(origin.get("rpy"), [0.0, 0.0, 0.0]))
                t[:3, 3] = torch.tensor(_floats(origin.get("xyz"), [0.0, 0.0, 0.0]), dtype=torch.float64)
            acc = acc @ t
            if j.get("type") == "fixed":
                continue
            axis = torch.tensor(_floats(j.find("axis").get("xyz") if j.find("axis") is not None else None, [1.0, 0.0, 0.0]),
                                dtype=torch.float64)
            pre.append(acc)
            axes.append(axis / torch.linalg.norm(axis))
            limit = j.find("limit")
            if j.get("type") == "continuous" or limit is None:
                lower.append(-float("inf"))
                upper.append(float("inf"))
            else:
                lower.append(float(limit.get("lower", "-inf")))
                upper.append(float(limit.get("upper", "inf")))
            acc = torch.eye(4, dtype=torch.float64)

        self.joint_names = list(joint_names)
        self.n = len(joint_names)
        self.device, self.dtype = torch.device(device), dtype
        self._pre = torch.stack(pre).to(self.device, dtype)  # (n, 4, 4)
        self._axes = torch.stack(axes).to(self.device, dtype)  # (n, 3)
        self._post = acc.to(self.device, dtype)  # (4, 4)
        self.lower = torch.tensor(lower, device=self.device, dtype=dtype)
        self.upper = torch.tensor(upper, device=self.device, dtype=dtype)

    def _walk(self, q: torch.Tensor):
        """Tool pose and, per joint, its world axis and origin. q: (B, n)."""
        b = q.shape[0]
        rot = torch.eye(3, device=q.device, dtype=q.dtype).expand(b, 3, 3)
        pos = torch.zeros(b, 3, device=q.device, dtype=q.dtype)
        axes_w, origins = [], []
        for k in range(self.n):
            pre = self._pre[k]
            pos = pos + rot @ pre[:3, 3]
            rot = rot @ pre[:3, :3]
            axes_w.append(rot @ self._axes[k])
            origins.append(pos)
            rot = rot @ axis_angle_matrix(self._axes[k], q[:, k])
        pos = pos + rot @ self._post[:3, 3]
        rot = rot @ self._post[:3, :3]
        return pos, rot, torch.stack(axes_w, dim=1), torch.stack(origins, dim=1)

    def fk(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tool positions (B, 3) and rotation matrices (B, 3, 3) in the base frame."""
        pos, rot, _, _ = self._walk(q)
        return pos, rot

    def jacobian(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tool position, rotation and the (B, 6, n) Jacobian: linear rows over angular
        rows, base-frame axes at the tool origin (pinocchio's LOCAL_WORLD_ALIGNED)."""
        pos, rot, axes_w, origins = self._walk(q)
        linear = torch.cross(axes_w, pos.unsqueeze(1) - origins, dim=-1)  # (B, n, 3)
        jac = torch.cat([linear, axes_w], dim=-1).transpose(1, 2)  # (B, 6, n)
        return pos, rot, jac

    def ik(
        self,
        seed: torch.Tensor,
        target_pos: torch.Tensor,
        target_rot: torch.Tensor,
        lower: torch.Tensor | None = None,
        upper: torch.Tensor | None = None,
        iterations: int = 30,
        damping: float = 0.03,
        rot_weight: float = 0.3,
        max_iter_step: float = 0.05,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Damped least squares from ``seed`` (B, n) to the target poses.

        Returns (joints (B, n), position error (B,) in m, orientation error (B,) in rad).
        An environment that has converged stops updating, as the original's early exit.
        """
        lo = self.lower if lower is None else lower
        hi = self.upper if upper is None else upper
        q = seed.clone()
        weights = torch.tensor([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight], device=q.device, dtype=q.dtype)
        eye = torch.eye(6, device=q.device, dtype=q.dtype) * damping**2
        active = torch.ones(q.shape[0], dtype=torch.bool, device=q.device)
        for _ in range(iterations):
            pos, rot, jac = self.jacobian(q)
            e_pos = target_pos - pos
            e_rot = log3(target_rot @ rot.transpose(-1, -2))
            converged = (torch.linalg.norm(e_pos, dim=-1) < 1e-5) & (torch.linalg.norm(e_rot, dim=-1) < 1e-4)
            active = active & ~converged
            if not bool(active.any()):
                break
            jw = jac * weights.view(1, 6, 1)
            err = torch.cat([e_pos, e_rot], dim=-1) * weights
            dq = (jw.transpose(1, 2) @ torch.linalg.solve(jw @ jw.transpose(1, 2) + eye, err.unsqueeze(-1))).squeeze(-1)
            biggest = dq.abs().amax(dim=-1, keepdim=True)
            dq = torch.where(biggest > max_iter_step, dq * (max_iter_step / biggest.clamp_min(1e-30)), dq)
            q = torch.where(active.unsqueeze(-1), torch.minimum(torch.maximum(q + dq, lo), hi), q)
        pos, rot = self.fk(q)
        e_pos = target_pos - pos
        e_rot = log3(target_rot @ rot.transpose(-1, -2))
        return q, torch.linalg.norm(e_pos, dim=-1), torch.linalg.norm(e_rot, dim=-1)

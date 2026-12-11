"""A scripted top-down pick and place for T1, batched: the check that the scene, the
contact values and the command path can do the task at all (plan, gate G1b). The same
phases as the repo's ``scripted_pick_place`` operator.
"""

from __future__ import annotations

import torch

from . import assets
from . import t1


class ScriptedPickPlace:
    def __init__(self, env, approach_height: float = 0.08, carry_clearance: float = 0.04, xy_tol: float = 0.008,
                 z_tol: float = 0.008, close_wait: int = 12, grasp_dz: float = 0.0, step_size: float = 0.01,
                 release_dwell: int = 0, place_offset: torch.Tensor | None = None):
        self.env = env
        # Keep hold of the cylinder for this many steps after setting it down (0: open at
        # once), and set it down this far (N, 2) from the shelf centre. Both are for
        # recording training reset states (reset_states.py).
        self.release_dwell, self.place_offset = release_dwell, place_offset
        self.dwelt = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.approach_height, self.carry_clearance = approach_height, carry_clearance
        self.xy_tol, self.z_tol, self.close_wait, self.grasp_dz, self.step = xy_tol, z_tol, close_wait, grasp_dz, step_size
        self.closing = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.prev_grip = torch.zeros(env.num_envs, device=env.device)
        self.gripping = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids) -> None:
        self.closing[env_ids] = 0

    def __call__(self) -> torch.Tensor:
        env = self.env
        fc, obj = t1.finger_center(env), t1.object_position(env)
        grip = t1.action_term(env).gripper_position()
        top = t1.shelf_top_center(env).clone()
        if self.place_offset is not None:
            top[:, :2] += self.place_offset
        placed = t1.on_shelf(env)
        grasp = obj + torch.tensor([0.0, 0.0, self.grasp_dz], device=env.device)
        xy_off = (fc[:, :2] - obj[:, :2]).norm(dim=-1)
        near = (xy_off < 0.025) & ((fc[:, 2] - grasp[:, 2]).abs() < 0.03)
        # The fingers take over a second to reach the cylinder. It is held once the
        # gripper, asked to close, has stopped moving short of fully closed; it stays
        # held until the gripper is asked to open.
        stalled = (grip - self.prev_grip).abs() < 0.004
        self.prev_grip = grip.clone()
        caught = (self.closing >= 3) & stalled & (grip > 0.15) & (grip < 0.80) & near
        self.gripping = (self.gripping | caught) & (self.closing > 0)
        held = self.gripping

        target, g = fc.clone(), torch.zeros(env.num_envs, device=env.device)  # default: stay
        place_obj_z = top[:, 2] + assets.OBJECT_HEIGHT / 2 + 0.004
        # Where the fingertips are relative to the cylinder's centre while it is held.
        # Not zero: the tips swing down as the fingers close, further on a thinner cylinder.
        hold_dz = fc[:, 2] - obj[:, 2]
        carry_z = place_obj_z + hold_dz + self.carry_clearance
        to_place = (obj[:, :2] - top[:, :2]).norm(dim=-1)

        # --- holding: lift, carry, lower, open
        lift = held & (to_place > self.xy_tol) & (fc[:, 2] < carry_z - 0.015)
        carry = held & (to_place > self.xy_tol) & ~lift
        lower = held & (to_place <= self.xy_tol) & (obj[:, 2] - place_obj_z > self.z_tol)
        release = held & (to_place <= self.xy_tol) & ~lower
        target[lift, 2] = carry_z[lift]
        target[carry, :2] = (top[:, :2] + fc[:, :2] - obj[:, :2])[carry]
        target[carry, 2] = carry_z[carry]
        target[lower, :2] = (top[:, :2] + fc[:, :2] - obj[:, :2])[lower]
        target[lower, 2] = (place_obj_z + hold_dz)[lower]
        self.dwelt = torch.where(release, self.dwelt + 1, torch.zeros_like(self.dwelt))
        dwell = release & (self.dwelt <= self.release_dwell)
        target[dwell, 2] = (top[:, 2] + assets.OBJECT_HEIGHT / 2 + hold_dz)[dwell]
        g[lift | carry | lower | dwell] = -1.0
        g[release & ~dwell] = 1.0

        # --- not holding
        free = ~held
        done = free & placed
        back_off = done & (fc[:, 2] - obj[:, 2] < 0.07)
        target[back_off, 2] = fc[back_off, 2] + 0.02
        g[done] = 1.0
        go = free & ~placed
        pre_z = grasp[:, 2] + self.approach_height
        closing = go & (self.closing > 0)
        retry = closing & ((self.closing >= self.close_wait + 15) | (grip > 0.80))
        g[closing] = -1.0
        g[retry] = 1.0
        target[retry, 2] = pre_z[retry]
        moving = go & ~closing
        reopen = moving & (grip > 0.10)
        g[reopen] = 1.0
        target[reopen, 2] = fc[reopen, 2] + 0.01
        seek = moving & ~reopen
        far = seek & (xy_off > self.xy_tol)
        rise = far & (fc[:, 2] < pre_z - 0.02) & (xy_off > 0.03)
        approach = far & ~rise
        target[rise, 2] = pre_z[rise]
        target[approach, :2] = grasp[approach, :2]
        target[approach, 2] = torch.where(xy_off > 0.03, torch.maximum(pre_z, fc[:, 2]), pre_z)[approach]
        descend = seek & ~far & (fc[:, 2] - grasp[:, 2] > self.z_tol)
        target[descend] = grasp[descend]
        close = seek & ~far & ~descend
        g[close] = -1.0

        # closing-step counter: runs while closing or holding, resets on open
        self.closing = torch.where(g < 0, self.closing + 1, torch.zeros_like(self.closing))
        delta = ((target - fc) / self.step).clamp(-1.0, 1.0)
        return torch.cat([delta, g.unsqueeze(-1)], dim=-1)

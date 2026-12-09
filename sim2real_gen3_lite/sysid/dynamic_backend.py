"""A fake arm with a response: the trajectory controller and actuator model of
``control_model.trajectory`` running in wall-clock time behind the fake backend.

For rehearsing the recorder and the fit without an arm, and for tests: the fit should
recover the controller mode and the response this backend was given.
"""

import threading
import time

import numpy as np
import torch

from lerobot_robot_ros import FakeArmBackend

from ..control_model.trajectory import ActuatorConfig, ActuatorModel, TrajectoryConfig, TrajectoryController


class DynamicArmBackend(FakeArmBackend):
    def __init__(self, config, start_joints=None, trajectory: TrajectoryConfig | None = None,
                 actuator: ActuatorConfig | None = None, dt: float = 0.001, gripper_speed: float = 0.6,
                 noise_rad: float = 0.0, clock=time.monotonic, gripper_stop: float | None = None):
        super().__init__(config, start_joints)
        self._traj_cfg = trajectory or TrajectoryConfig(action_time_s=config.action_time_from_start_sec)
        n = len(self._arm)
        self._traj = TrajectoryController(self._traj_cfg, 1, n, dtype=torch.float64)
        self._act = ActuatorModel(actuator or ActuatorConfig(), 1, n, dt, dtype=torch.float64)
        q = torch.tensor(self.joints).view(1, n)
        self._traj.reset(q)
        self._act.reset(q)
        self._dt, self._clock, self._now = dt, clock, None
        self._gripper_goal, self._gripper_speed = self.gripper, gripper_speed
        self._gripper_stop = gripper_stop  # an object between the fingers: the gripper cannot close past this reading
        self._noise, self._rng = noise_rad, np.random.default_rng(0)
        self._lock = threading.Lock()

    def _advance(self) -> None:
        now = self._clock()
        if self._now is None:
            self._now = now
        while self._now + self._dt <= now:
            des, _ = self._traj.advance(self._dt)
            self._act.step(des)
            step = self._gripper_speed * self._dt
            self.gripper += float(np.clip(self._gripper_goal - self.gripper, -step, step))
            if self._gripper_stop is not None:
                self.gripper = min(self.gripper, self._gripper_stop)
            self._now += self._dt
        self.joints = self._act.q[0].numpy().copy()

    def joint_positions(self) -> dict[str, float]:
        with self._lock:
            self._advance()
            out = super().joint_positions()
        if self._noise:
            for j in self._arm:
                out[f"{j}.pos"] += float(self._rng.normal(scale=self._noise))
        return out

    def send_action(self, action):
        with self._lock:
            self._advance()
            self.sent.append({k: float(v) for k, v in action.items()})
            goal = torch.tensor([[float(action[f"{j}.pos"]) for j in self._arm]], dtype=torch.float64)
            self._traj.set_goal(goal, self._act.q, self._act.v)
            if "gripper.pos" in action:
                self._gripper_goal = float(action["gripper.pos"])
        return action

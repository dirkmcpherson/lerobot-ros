"""Where the object is, for a state teacher on the real arm with no camera (plan, arm R0).
Numpy only: the training side evaluates its teachers through the same class."""

from __future__ import annotations

import numpy as np


class KnownStartObject:
    """Object position for a state teacher on the real arm (plan, arm R0), with no camera.

    The object starts on a measured mark. It is taken to stay there until the gripper,
    asked to close, stalls partway (the fingers stopped on something); from then it
    moves with the tool, and when the gripper is asked to open it stays where it was
    released. If the fingers close the rest of the way while it is held, it has slipped
    out, and it is taken to stay where it was then.

    ``gripper_command`` is the policy's code (0 close, 1 stay, 2 open). The robot class
    keeps closing after one "close" until it is told to open, and so does this.

    ``held_offset`` is where the object sits relative to the tool point once it is in
    the hand (base frame, m; the tool's orientation is frozen). A teacher closes the
    gripper while the arm is still moving and drags the object a few centimetres before
    the stall is confirmed, so where the object stood says little about where it is in
    the hand; the fingers do. The contract carries the offset its policy holds the
    object at in simulation (``start_region["held_offset"]``). Without it, the object
    is taken to have stayed on its mark until the fingers stopped.
    """

    def __init__(self, start_xyz, gripper_open: float, gripper_close: float, stall_band=(0.15, 0.9), stall_steps: int = 3,
                 held_offset=None):
        self.pos = np.asarray(start_xyz, float).copy()
        self._held = None if held_offset is None else np.asarray(held_offset, float)
        self._open, self._close = gripper_open, gripper_close
        self._band, self._need = stall_band, stall_steps
        self._offset: np.ndarray | None = None
        self._last, self._still = None, 0
        self._closing = False
        self._prev_tool: np.ndarray | None = None
        self._tool_at_stall: np.ndarray | None = None

    def update(self, tool_xyz, gripper_pos: float, gripper_command: float) -> np.ndarray:
        tool = np.asarray(tool_xyz, float)
        frac = (gripper_pos - self._open) / (self._close - self._open)
        if gripper_command >= 2:
            self._closing = False
        elif gripper_command <= 0:
            self._closing = True
        moving = self._last is None or abs(frac - self._last) > 0.01
        if moving or not self._closing:
            # Not closing counts as moving: a stall seen before an "open" says nothing
            # about where the tool is at the next grasp.
            self._still, self._tool_at_stall = 0, None
        else:
            self._still += 1
            if self._tool_at_stall is None:
                # The fingers had stopped by the previous step. If the arm has started to
                # lift while the stall is being confirmed, the object went with it from there.
                self._tool_at_stall = tool if self._prev_tool is None else self._prev_tool
        self._last, self._prev_tool = frac, tool
        if not self._closing or (self._offset is not None and frac >= self._band[1]):
            self._offset = None  # asked to open, or the fingers closed past it: it stays where it was
        elif self._offset is None:
            stalled = self._band[0] < frac < self._band[1] and self._still >= self._need
            if stalled and np.linalg.norm(self._tool_at_stall[:2] - self.pos[:2]) < 0.04:
                self._offset = self.pos - self._tool_at_stall if self._held is None else self._held
        if self._offset is not None:
            self.pos = tool + self._offset
        return self.pos

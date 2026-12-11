"""Record the arm's response to a fixed sequence of small moves. THIS MOVES THE ARM.

The operator runs it, with the driver up, the arm homed and a hand on the emergency stop:

    . gen3_lite_env.sh
    python -m sim2real_gen3_lite.sysid.record --robot.type=gen3_lite_hil \
        --robot.reset_joint_positions='[0.323,-0.356,1.508,1.571,1.278,-0.201]' \
        --out=recordings/sysid_stock_a.npz --run.confirm_motion=true

The arm moves to the reset pose with the guarded joint move, then follows the plan below
through ``Gen3LiteHil.send_action`` at the control rate, staying within ``reach_cm`` of
the reset pose on each axis, while the joint state is sampled as fast as it arrives. It
records every joint command with its send time and every joint state with its time, and
changes nothing on the robot.

The plan, per axis x, y, z (z upward first): a single step; a run of steps out and back
with a pause; a run with an immediate reversal; half-size steps; then, on all axes at
once, a fixed pseudo-random sequence (the held-out part for the fit).

Record at least twice per controller configuration (plan, gate G0 notes which yaml the
driver was started with; pass it as ``--note``). Rehearse without an arm, on a fake arm
given a response (``start,interpolation,delay_s,natural_freq_hz,damping_ratio``), which
the fit should then recover:

    python -m sim2real_gen3_lite.sysid.record --robot.type=gen3_lite_hil_fake \
        --robot.urdf_path=tests/fixtures/gen3_lite.urdf \
        --robot.reset_joint_positions='[0.323,-0.356,1.508,1.571,1.278,-0.201]' \
        --rehearse=measured,linear,0.03,5,0.8 --out=/tmp/rehearsal.npz

Without ``--rehearse`` the fake arm jumps to each target, which no controller model
fits: the recorder runs, and the fit rightly fails its gate.

Three more kinds of recording, all through the same guarded path:

* The gripper. With ``--robot.use_gripper=true`` the EMPTY gripper closes and opens
  ``--gripper_cycles`` times after the arm moves (default 2; 0 skips it). The fit reads
  its speed and delay.
* The gripper on the object. ``--arm_plan=false --descend_cm=12.5`` skips the arm moves,
  lowers the open gripper straight down from the reset pose by that much, closes and
  opens, and rises again. Stand the cylinder on the table directly under the tool
  first. The fit reports the reading the gripper stops at.
* A replay. ``--plan_file=config/sim2real/replay/t1_teacher_0.npz`` drives a recorded
  action sequence (a simulated teacher's) instead of the excitation plan, in an EMPTY
  workspace: no cylinder, no shelf. Give these to the fit with ``--validate``. The same
  sequence with the cylinder on the mark it started from and the shelf in place is the
  open-loop contact test of ``docs/GEN3_LITE_ARM_SESSION_2.md``.

Every recording starts with a checked move to the reset pose (``route.py``) and ends
with one, so the arm is at the reset pose when the command returns.
"""

import json
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lerobot.configs import parser
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.utils.robot_utils import precise_sleep

from ..route import go_to_reset, require_no_homing_on_connect

logger = logging.getLogger(__name__)
from .recording import load  # noqa: F401  (kept importable from here)

AXES = ("delta_x", "delta_y", "delta_z")


def excitation_plan(reach_steps: int = 5, pause: int = 8, random_steps: int = 80, seed: int = 0) -> np.ndarray:
    """(K, 3) actions in [-1, 1]. Along each axis the offset from the start stays within
    ``reach_steps`` full steps and returns to zero."""
    rows: list[list[float]] = []

    def run(axis: int, values: list[float]) -> None:
        for v in values:
            a = [0.0, 0.0, 0.0]
            a[axis] = v
            rows.append(a)

    n = reach_steps
    for axis in (2, 0, 1):
        run(axis, [1.0] + [0.0] * pause + [-1.0] + [0.0] * pause)  # single steps
        run(axis, [1.0] * n + [0.0] * pause + [-1.0] * n + [0.0] * pause)  # run, pause, back
        run(axis, [1.0] * n + [-1.0] * n + [0.0] * pause)  # immediate reversal
        run(axis, [0.5] * n + [0.0] * pause + [-0.5] * n + [0.0] * pause)  # half steps
    rng = np.random.default_rng(seed)
    offset = np.zeros(3)
    for _ in range(random_steps):
        a = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=3)
        a[2] = abs(a[2]) if offset[2] <= 0 else a[2]  # never below the start height
        a = np.where(np.abs(offset + a) > n, -np.sign(offset) * np.abs(a), a)
        a = np.where(np.abs(offset + a) > n, 0.0, a)
        offset += a
        rows.append(a.tolist())
    while np.any(np.abs(offset) > 1e-9):  # walk back
        a = -np.clip(offset, -1.0, 1.0)
        offset += a
        rows.append(a.tolist())
    rows += [[0.0, 0.0, 0.0]] * pause
    return np.array(rows)


GRIPPER_KEY = "gripper"
CLOSE, STAY, OPEN = 0.0, 1.0, 2.0  # the robot class's gripper codes


def compose_plan(arm_plan: np.ndarray | None, period_s: float, gripper_cycles: int = 0, gripper_hold_s: float = 3.0) -> np.ndarray:
    """(K, 4) actions: x, y, z in [-1, 1] and a gripper code (0 close, 1 stay, 2 open).

    The arm plan (three or four columns), then the gripper closed and opened
    ``gripper_cycles`` times with each command held ``gripper_hold_s``. May be empty.
    """
    rows: list[list[float]] = []
    if arm_plan is not None and len(arm_plan):
        arm_plan = np.asarray(arm_plan, float)
        if arm_plan.ndim != 2 or arm_plan.shape[1] not in (3, 4):
            raise ValueError(f"a plan is (K, 3) or (K, 4), got {arm_plan.shape}")
        codes = arm_plan[:, 3] if arm_plan.shape[1] == 4 else np.full(len(arm_plan), STAY)
        rows += np.column_stack([np.clip(arm_plan[:, :3], -1.0, 1.0), codes]).tolist()
    if gripper_cycles > 0:
        hold = max(1, round(gripper_hold_s / period_s))
        for _ in range(gripper_cycles):
            rows += [[0.0, 0.0, 0.0, CLOSE]] * hold + [[0.0, 0.0, 0.0, OPEN]] * hold
    plan = np.array(rows, float).reshape(-1, 4)
    if not np.isin(plan[:, 3], (CLOSE, STAY, OPEN)).all():
        raise ValueError("gripper codes are 0 (close), 1 (stay) or 2 (open)")
    return plan


def load_plan_file(path: str | Path) -> np.ndarray:
    """A replay file: ``actions`` (K, 3) or (K, 4), written by ``mjlab_gen3_lite.export_replay``."""
    with np.load(path, allow_pickle=False) as f:
        return np.asarray(f["actions"], float)


def full_step_m(cfg) -> float:
    """Tool travel of one full-size action: the step size, capped by the step and speed limits."""
    return min(cfg.ee_step_size_m, cfg.max_ee_step_m, cfg.max_ee_speed_m_s * cfg.control_period_s)


def goal_time_s(cfg) -> float:
    """How far ahead each one-point trajectory goal is due (ROS 2 backend:
    ``action_time_from_start_sec``; Genesis backend: ``action_time_s``)."""
    return float(getattr(cfg, "action_time_s", None) or cfg.action_time_from_start_sec)


class StateSampler:
    """Polls the backend's joint state in a thread; keeps each new message once, stamped
    with the time it was received (poll time minus its age)."""

    def __init__(self, backend, arm_joints, gripper_joint, rate_hz: float = 250.0, clock=time.monotonic):
        self.backend, self.arm, self.gripper = backend, list(arm_joints), gripper_joint
        self.period, self.clock = 1.0 / rate_hz, clock
        self.t: list[float] = []
        self.q: list[list[float]] = []
        self.g: list[float] = []
        self.v: list[list[float]] = []
        self.has_velocities: bool | None = None
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def sample(self) -> None:
        now = self.clock()
        age = self.backend.joint_state_age
        pos = self.backend.joint_positions()
        stamp = now - (age or 0.0)
        q = [pos[f"{j}.pos"] for j in self.arm]
        if self.t and (stamp - self.t[-1] < 5e-4 or (q == self.q[-1] and stamp - self.t[-1] < 0.5 * self.period)):
            return
        self.t.append(stamp)
        self.q.append(q)
        self.g.append(pos.get(f"{self.gripper}.pos", float("nan")) if self.gripper else float("nan"))
        if self.has_velocities is not False:
            try:
                vel = self.backend.joint_velocities()
                self.v.append([float(vel[f"{j}.vel"]) for j in self.arm])
                self.has_velocities = True
            except (KeyError, ValueError):  # /joint_states without velocities
                self.has_velocities = False
                self.v = []

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self.sample()
            except Exception as e:  # a stalled /joint_states must not end the sampling silently
                if len(self.errors) < 20:
                    self.errors.append(f"{type(e).__name__}: {e}")
            time.sleep(max(self.period - (time.perf_counter() - t0), 0.0))

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2.0)


def record(robot, plan: np.ndarray, note: str = "", settle_s: float = 1.0, clock=time.monotonic,
           gripper_cycles: int = 0, gripper_hold_s: float = 3.0, kind: str = "excitation", descend_m: float = 0.0,
           reset_via=None, return_to_reset: bool = True) -> dict:
    """Drive ``plan`` through a connected ``Gen3LiteHil`` and return the recording.

    ``plan`` is (K, 3), or (K, 4) with gripper codes; it may be empty. Then, with
    ``gripper_cycles`` and ``robot.use_gripper``, the gripper is closed and opened that
    many times, each command held ``gripper_hold_s``, the arm still. With ``descend_m``
    the tool is first lowered straight down by that much and raised again afterwards.

    The descent counts the distance the robot class applied, not the commands sent:
    the class shortens a command when the arm lags behind (12 full steps moved a lagging
    arm 7.7 cm in rehearsal), so commands are sent until the distance is covered.

    The arm starts at the configuration's reset pose and, with ``return_to_reset``, is
    driven back to it once the recording is over (the plan itself ends 2 to 3 cm away:
    it undoes commanded steps, and the robot class shortens some). Both moves are checked
    against the workspace guard first and go through ``reset_via`` if the straight path
    is blocked (``route.py``)."""
    cfg = robot.config
    iface = cfg.ros2_interface
    arm = list(iface.arm_joint_names)
    period = cfg.control_period_s
    backend = robot.backend
    plan = compose_plan(plan, period)
    cycles = compose_plan(None, period, gripper_cycles if cfg.use_gripper else 0, gripper_hold_s)
    if not cfg.use_gripper and (bool((plan[:, 3] != STAY).any()) or descend_m > 0):
        raise ValueError("the plan commands the gripper: pass --robot.use_gripper=true")
    if descend_m > 0 and not len(cycles):
        raise ValueError("a descent is for closing on an object: it needs gripper_cycles > 0")
    if not len(plan) and not len(cycles):
        raise ValueError("nothing to do: no arm plan and no gripper cycles")
    cmd_t, cmd_q, cmd_g = [], [], []
    original = backend.send_action

    def tap(action):
        cmd_t.append(clock())
        cmd_q.append([float(action[f"{j}.pos"]) for j in arm])
        cmd_g.append(float(action.get("gripper.pos", float("nan"))))
        return original(action)

    reset = cfg.reset_joint_positions
    if reset is not None:
        go_to_reset(robot, reset, reset_via)
    time.sleep(settle_s)
    applied, act_t, sent = [], [], []
    descended_m = 0.0
    zero = dict.fromkeys(AXES, 0.0)
    try:
        with StateSampler(backend, arm, iface.gripper_joint_name, clock=clock) as sampler:
            for _ in range(max(2, round(0.3 / period))):  # the state before the first command; keeps the watchdog quiet
                robot.send_action(zero)
                robot.get_observation()
                precise_sleep(period)
            backend.send_action = tap
            next_send = time.perf_counter()

            def send(action) -> dict:
                nonlocal next_send
                precise_sleep(max(next_send - time.perf_counter(), 0.0))
                next_send = time.perf_counter() + period
                act_t.append(clock())
                command = dict(zip(AXES, [float(v) for v in action[:3]], strict=True))
                if cfg.use_gripper:
                    command[GRIPPER_KEY] = float(action[3])
                out = robot.send_action(command)
                sent.append([float(v) for v in action])
                applied.append([out[k] for k in AXES])
                robot.get_observation()  # keeps the adapter's stale-data check running
                return out

            def travel(target_units: float, direction: float) -> None:
                """Straight along z until the applied distance since the reset pose is ``target_units``."""
                nonlocal height_units
                stuck = 0
                for _ in range(4 * round(abs(target_units - height_units)) + 20):
                    remaining = (target_units - height_units) * direction
                    if remaining < 0.02:
                        return
                    moved = send([0.0, 0.0, direction * min(1.0, remaining), OPEN])["delta_z"]
                    height_units += moved
                    stuck = stuck + 1 if abs(moved) < 0.02 else 0
                    if stuck >= 5:  # a limit of the robot class holds the tool here
                        return

            height_units = 0.0
            for action in plan:
                send(action)
            pause = [[0.0, 0.0, 0.0, OPEN if descend_m > 0 else STAY]] * max(1, round(1.0 / period))
            if descend_m > 0:
                travel(-descend_m / cfg.ee_step_size_m, -1.0)
                descended_m = -height_units * cfg.ee_step_size_m
                for action in pause:
                    send(action)
            for action in cycles:
                send(action)
            if descend_m > 0:
                travel(0.0, 1.0)
                for action in pause:
                    send(action)
            for _ in range(round(settle_s / period)):  # let the arm settle, still commanding
                precise_sleep(max(next_send - time.perf_counter(), 0.0))
                next_send = time.perf_counter() + period
                robot.send_action(zero)
                robot.get_observation()
    finally:
        backend.send_action = original
        robot.hold("recording done")
    counters = dict(robot.counters())
    return_error = ""
    if reset is not None and return_to_reset:
        # The recording is complete: a return move that fails (or is interrupted) must not lose it.
        try:
            go_to_reset(robot, reset, reset_via)
        except (Exception, KeyboardInterrupt) as e:
            return_error = f"{type(e).__name__}: {e}"
            logger.error(f"The recording is complete, but the return to the reset pose failed: {return_error}")
            try:
                robot.hold("return to reset failed")
            except Exception as hold_error:
                logger.error(f"Hold failed: {hold_error}")
    if sampler.errors:
        raise RuntimeError(f"joint-state sampling failed {len(sampler.errors)} or more times; first: {sampler.errors[0]}. "
                           "The recording is not usable.")
    t0 = cmd_t[0] if cmd_t else 0.0
    intervals = np.diff(sampler.t)
    meta = {
        "kind": kind, "descended_m": round(descended_m, 4), "joint_state_rate_hz": round(float(1.0 / np.median(intervals)), 1) if len(intervals) else None,
        "joint_state_has_velocities": bool(sampler.has_velocities), "use_gripper": bool(cfg.use_gripper),
        "gripper_open_position": float(iface.gripper_open_position), "gripper_close_position": float(iface.gripper_close_position),
        "note": note, "robot_type": str(getattr(cfg, "type", "")), "arm_joints": arm, "control_period_s": period,
        "action_time_s": goal_time_s(cfg), "stream_velocities": bool(getattr(cfg, "stream_velocities", False)),
        "ee_step_size_m": cfg.ee_step_size_m,
        "reset_joint_positions": None if reset is None else list(reset), "counters": counters,
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "urdf_path": cfg.urdf_path,
        # Empty when the arm is back at the reset pose (or was not asked to go); otherwise why it is not.
        "return_to_reset_error": return_error,
    }
    return {
        "cmd_t": np.array(cmd_t) - t0, "cmd_q": np.array(cmd_q), "cmd_gripper": np.array(cmd_g),
        "action_t": np.array(act_t) - t0, "action": np.array(sent).reshape(-1, 4), "applied": np.array(applied).reshape(-1, 3),
        "state_t": np.array(sampler.t) - t0, "state_q": np.array(sampler.q), "state_gripper": np.array(sampler.g),
        "state_v": np.array(sampler.v) if sampler.has_velocities and len(sampler.v) == len(sampler.t) else np.zeros((0, len(arm))),
        "meta": json.dumps(meta),
    }


def save(path: str | Path, recording: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **recording)




def rehearsal_robot(robot_cfg, response: str):
    """The real ``Gen3LiteHil`` on a fake arm with the given response."""
    from lerobot_robot_ros import Gen3LiteHil
    from lerobot_robot_ros.ee_delta import ArmKinematics

    from ..control_model.trajectory import ActuatorConfig, TrajectoryConfig
    from .dynamic_backend import DynamicArmBackend

    if not str(getattr(robot_cfg, "type", "")).endswith("_fake"):
        raise SystemExit("--rehearse is for --robot.type=gen3_lite_hil_fake only")
    start, interpolation, delay, freq, zeta = response.split(",")
    iface = robot_cfg.ros2_interface
    backend = DynamicArmBackend(
        robot_cfg, start_joints=robot_cfg.reset_joint_positions,
        trajectory=TrajectoryConfig(goal_time_s(robot_cfg), start, interpolation),
        actuator=ActuatorConfig(float(delay), float(freq), float(zeta)), noise_rad=2e-5,
    )
    return Gen3LiteHil(robot_cfg, backend=backend, kinematics=ArmKinematics(robot_cfg.urdf_path, iface.arm_joint_names, iface.ee_link))


@dataclass
class RecordConfig:
    robot: RobotConfig
    out: str = ""
    # Furthest the plan goes from the reset pose along each axis.
    reach_cm: float = 5.0
    random_steps: int = 80
    seed: int = 0
    # Free text stored with the recording: which controller yaml the driver runs, payload...
    note: str = ""
    # Fake arm only: give it this response (see the module docstring).
    rehearse: str = ""
    # With --robot.use_gripper=true: close and open the gripper this many times after
    # the arm moves, each command held gripper_hold_s. Empty gripper unless descend_cm is set.
    gripper_cycles: int = 2
    gripper_hold_s: float = 3.0
    # False: skip the arm's excitation moves (for a gripper-only recording).
    arm_plan: bool = True
    # Before the gripper cycles, lower the tool straight down from the reset pose by this
    # much, and raise it again afterwards: closes the gripper on an object standing on
    # the table under the tool. The robot's own tool box and guard still apply.
    descend_cm: float = 0.0
    # Drive this recorded action sequence instead of the excitation plan (see the docstring).
    plan_file: str = ""
    # Joint pose to go through when the workspace guard blocks the straight joint path
    # to the reset pose (route.py). For T1: t1_task.RESET_VIA, set in config/sim2real/t1_sysid.json.
    reset_via: list[float] | None = None


def main() -> None:
    from hilserl_gen3_lite.settings import pop_run_settings, require_motion_confirmation

    run_settings, sys.argv = pop_run_settings()
    import lerobot_robot_ros  # noqa: F401

    @parser.wrap()
    def cli(cfg: RecordConfig) -> None:
        if not cfg.out:
            raise SystemExit("Pass --out=<file.npz>.")
        if not hasattr(cfg.robot, "ee_limits"):
            raise SystemExit("Needs --robot.type=gen3_lite_hil (or gen3_lite_hil_fake).")
        require_motion_confirmation(cfg.robot, run_settings)
        require_no_homing_on_connect(cfg.robot)
        period = cfg.robot.control_period_s
        step_cm = full_step_m(cfg.robot) * 100
        cycles = cfg.gripper_cycles if cfg.robot.use_gripper else 0
        descend_m = cfg.descend_cm / 100.0
        if cfg.plan_file:
            if descend_m:
                raise SystemExit("--plan_file replays a sequence as it is: do not combine it with --descend_cm.")
            plan, kind, cycles = load_plan_file(cfg.plan_file), "replay", 0
            what = (f"replay of {cfg.plan_file}, open loop (workspace EMPTY, or the cylinder on this sequence's mark and "
                    "the shelf in place: whichever the session's step says)")
        else:
            if descend_m and not cycles:
                raise SystemExit("--descend_cm is for closing on an object: it needs --robot.use_gripper=true and gripper_cycles > 0.")
            plan = (excitation_plan(max(1, int(cfg.reach_cm / step_cm)), random_steps=cfg.random_steps, seed=cfg.seed)
                    if cfg.arm_plan else np.zeros((0, 3)))
            kind = "gripper_on_object" if descend_m else ("excitation" if cfg.arm_plan else "gripper")
            parts = []
            if cfg.arm_plan:
                parts.append(f"small moves within {cfg.reach_cm:.0f} cm of the reset pose on each axis, upward first")
            if descend_m:
                parts.append(f"STRAIGHT DOWN {cfg.descend_cm:.1f} cm from the reset pose "
                             "(the object stands on the table under the tool)")
            if cycles:
                parts.append(f"gripper closes and opens {cycles} times" + ("" if descend_m else " (EMPTY gripper)"))
            if descend_m:
                parts.append("back up")
            what = "; then ".join(parts)
        seconds = (len(plan) + 2 * cycles * round(cfg.gripper_hold_s / period)) * period + (4 * descend_m / 0.1 if descend_m else 0)
        print(f"Plan, about {seconds:.0f} s: {what}. Starting in 5 s. "
              "Ctrl+C or the emergency stop aborts.", flush=True)
        time.sleep(5)
        if cfg.rehearse:
            robot = rehearsal_robot(cfg.robot, cfg.rehearse)
        else:
            robot = make_robot_from_config(cfg.robot)
        robot.connect()
        try:
            rec = record(robot, plan, cfg.note or (f"rehearsal {cfg.rehearse}" if cfg.rehearse else ""), kind=kind,
                         gripper_cycles=cycles, gripper_hold_s=cfg.gripper_hold_s, descend_m=descend_m, reset_via=cfg.reset_via)
        finally:
            robot.disconnect()
        save(cfg.out, rec)
        meta = json.loads(rec["meta"])
        print(f"Saved {cfg.out}: {len(rec['cmd_t'])} commands, {len(rec['state_t'])} joint states at "
              f"{meta['joint_state_rate_hz']} Hz, velocities {'present' if meta['joint_state_has_velocities'] else 'ABSENT'}. "
              f"Limit counters: {meta['counters']}")
        if descend_m:
            print(f"The tool went down {meta['descended_m'] * 100:.1f} cm of the {cfg.descend_cm:.1f} cm asked.")
        clipped = {k: v for k, v in meta["counters"].items() if v and k in ("box_clipped_commands", "guard_blocks", "ik_rejections", "stale_stops")}
        if clipped:
            print(f"NOTE: a limit acted during the recording ({clipped}). Check the tool box against the plan before relying on it.")
        if meta["return_to_reset_error"]:
            raise SystemExit(f"The recording is saved, but THE ARM IS NOT AT THE RESET POSE: {meta['return_to_reset_error']}")

    cli()


if __name__ == "__main__":
    main()

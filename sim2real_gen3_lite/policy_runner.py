"""Run an exported policy on ``Gen3LiteHil``: the fake arm, the Genesis scene or the real arm.

ON THE REAL ARM THIS MOVES THE ARM. The operator runs it, with a hand on the emergency
stop; it refuses to start there without ``--run.confirm_motion=true``:

    . gen3_lite_env.sh
    python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_real_teacher.json \
        --policy_dir=exports/teacher_t1 --run.dir=runs/r0_teacher --run.confirm_motion=true

In Genesis (no ROS; the flag is still required, as for the other entry points), with
the object start spread over T1's start region and success from the simulator's state:

    LEROBOT_ENV=lerobot-ros-genesis . gen3_lite_env.sh
    python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_genesis.json \
        --policy_dir=exports/teacher_t1 --run.dir=runs/g6_teacher --run.confirm_motion=true

On the fake arm (nothing moves; checks an export end to end):

    python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_fake.json \
        --policy_dir=exports/teacher_t1 --run.dir=runs/fake_check

``policy_dir`` holds ``contract.json`` and the TorchScript policy it names. Before the
robot is connected, the contract is checked against the robot configuration (limits,
tool box, frozen orientation, kinematics, cameras, the policy file's hash) and the
policy is called once on blank inputs; any difference stops the run with the list of
differences. Before each move to the reset pose, the path is checked against the
workspace guard (``route.py``); a blocked path stops the run with nothing commanded.

The policy is a TorchScript module called once per control period with a dict of
tensors and returning (1, 4): x, y, z in [-1, 1] and the gripper code (0 close, 1 stay,
2 open), or (1, 3) without a gripper:

    "state"        (1, S) float32   the contract's state keys, then (if the contract says
                                    so) the previous applied x, y, z and gripper command
    "privileged"   (1, P) float32   only for a state teacher: object centre minus tool
                                    position, then the centre of the shelf top
    "image.<cam>"  (1, T, h, w, 3) uint8   the last T preprocessed frames, newest last

Logs under ``--run.dir``: ``steps.csv`` (one row per command: observation, action,
applied action, limit counters), ``episodes.csv`` and ``run_meta.json``.
"""

import json
import logging
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from lerobot.robots import RobotConfig

from .contract import Contract, ContractMismatch, preprocess_image, require_match
from .known_start import KnownStartObject  # noqa: F401  (kept importable from here)
from .route import go_to_reset, require_no_homing_on_connect

logger = logging.getLogger(__name__)

STEP_FIELDS = (
    # period_s: time since the previous command; latency_s: observation read to command sent
    ["episode", "step", "t_s", "period_s", "latency_s"]
    + [f"obs.{k}" for k in ("joint_1.pos", "joint_2.pos", "joint_3.pos", "joint_4.pos", "joint_5.pos", "joint_6.pos",
                             "gripper.pos", "ee.x", "ee.y", "ee.z")]
    + ["action.x", "action.y", "action.z", "action.gripper", "applied.x", "applied.y", "applied.z"]
    + ["object.x", "object.y", "object.z"]
    + ["d.clipped_commands", "d.lead_clipped_commands", "d.box_clipped_commands", "d.joint_capped_commands",
       "d.guard_blocks", "d.ik_rejections", "d.stale_stops", "d.watchdog_trips"]
)
EPISODE_FIELDS = ["episode", "grid_index", "object_start", "success", "steps", "wall_time_s", "aborted",
                  "box_clipped_commands", "joint_capped_commands", "guard_blocks", "ik_rejections"]


@dataclass
class RunnerSettings:
    episodes: int = 10
    # None: the contract's episode length.
    episode_s: float | None = None
    # "task_state": the backend's privileged state decides (Genesis); "operator": asked
    # in the terminal after each episode; "none": not scored.
    success: str = "operator"
    # Steps the success condition must hold before the episode ends early (task_state).
    success_hold_steps: int = 5
    # "task_state" (Genesis), "known_start" (real arm, R0) or "none".
    privileged: str = "none"
    # Ask the operator to place the object on the next grid mark before each episode.
    prompt_object_placement: bool = False
    # Which marks of the contract's evaluation grid the episodes cycle through, by index.
    # Empty: all of them, in order. On the bench the outlines of neighbouring marks
    # overlap (the grid is 3 cm apart, the cylinder 5 cm across), so a run uses a few.
    marks: list[int] = field(default_factory=list)
    device: str = "cpu"
    reset_wait_s: float = 1.0
    # Differences from the contract to run with anyway, by name (see contract.require_match).
    # For the fake arm: ["command_path.guard.enabled"]. Refused on any other robot type.
    accept_mismatch: list[str] = field(default_factory=list)
    # Make every check that comes before connecting, print the result and stop. Nothing
    # is connected and nothing moves, so it needs no --run.confirm_motion and no run directory.
    check_only: bool = False
    # Joint pose to go through when the workspace guard blocks the straight joint path
    # to the reset pose (route.py). For T1: t1_task.RESET_VIA.
    reset_via: list[float] | None = None


@dataclass
class EpisodeResult:
    episode: int
    success: bool | None
    steps: int
    aborted: str = ""
    counters: dict = field(default_factory=dict)


class PolicyRunner:
    def __init__(self, robot, contract: Contract, policy: Callable, run_dir: str | Path, settings: RunnerSettings | None = None,
                 ask: Callable[[str], str] = input):
        from hilserl_gen3_lite.run_logging import CsvLog

        self.robot, self.contract, self.policy = robot, contract, policy
        self.settings = settings or RunnerSettings()
        self.ask = ask
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.steps_log = CsvLog(self.run_dir / "steps.csv", STEP_FIELDS)
        self.episodes_log = CsvLog(self.run_dir / "episodes.csv", EPISODE_FIELDS)
        self.period = contract.control_period_s
        self.use_gripper = "gripper" in contract.action_keys
        self._warm = False
        check_settings(contract, self.settings, robot)

    # ------------------------------------------------------------------ inputs

    def _task_state(self) -> dict | None:
        get = getattr(self.robot.backend, "task_state", None)
        return get() if callable(get) else None

    def _inputs(self, obs: dict, prev_applied: np.ndarray, prev_gripper: float, frames: dict, obj: np.ndarray | None,
                shelf: np.ndarray | None) -> dict[str, torch.Tensor]:
        spec, dev = self.contract.observation, self.settings.device
        state = [float(obs[k]) for k in spec.state_keys]
        if spec.previous_action:
            state += [*prev_applied.tolist(), prev_gripper]
        out = {"state": torch.tensor([state], dtype=torch.float32, device=dev)}
        if spec.privileged_keys:
            tool = np.array([obs["ee.x"], obs["ee.y"], obs["ee.z"]])
            priv = np.concatenate([obj - tool, shelf])
            out["privileged"] = torch.tensor(priv[None], dtype=torch.float32, device=dev)
        for cam, cam_spec in spec.cameras.items():
            frame = preprocess_image(torch.as_tensor(np.ascontiguousarray(obs[cam])), cam_spec)
            hist = frames[cam]
            hist.append(frame)
            while len(hist) < spec.image_history:  # start of an episode: repeat the first frame
                hist.appendleft(frame)
            out[f"image.{cam}"] = torch.stack(list(hist)).unsqueeze(0).to(dev)
        return out

    # ------------------------------------------------------------------ one episode

    def run_episode(self, episode: int, grid_index: int | None = None) -> EpisodeResult:
        from lerobot.utils.robot_utils import precise_sleep

        robot, s, spec = self.robot, self.settings, self.contract.observation
        reset = self.contract.command_path.get("reset_joint_positions")
        if reset is not None:
            # Guarded joint move, path checked first; opens the gripper; Genesis puts the object back.
            go_to_reset(robot, reset, s.reset_via)
            time.sleep(s.reset_wait_s)
        else:  # no reset pose in the contract: no move, as hilserl_gen3_lite.env
            robot.hold("episode start")

        start_xyz = None
        if grid_index is not None and self.contract.evaluation_grid:
            start_xyz = self.contract.evaluation_grid[grid_index % len(self.contract.evaluation_grid)]
            if s.prompt_object_placement:
                self.ask(f"Episode {episode}: place the object at grid mark {grid_index} "
                         f"(x {start_xyz[0]:.3f}, y {start_xyz[1]:.3f} m), then press Enter. ")
        task = self._task_state()
        if s.privileged == "task_state" and task is None:
            raise RuntimeError("privileged=task_state needs a backend with task_state() (the Genesis backend)")
        shelf = None  # the shelf top's centre, as the teacher was given it
        if spec.privileged_keys:
            if task is not None:
                shelf = np.asarray(task["shelf_position"], float) + [0.0, 0.0, float(task["shelf_size"][2]) / 2]
            else:
                shelf = np.asarray(self.contract.start_region["shelf_top"], float)
        tracker = None
        if s.privileged == "known_start":
            if start_xyz is None:
                raise RuntimeError("privileged=known_start needs an evaluation grid in the contract")
            cp = self.contract.command_path
            tracker = KnownStartObject(start_xyz, cp["gripper_open_position"], cp["gripper_close_position"],
                                       held_offset=self.contract.start_region.get("held_offset"))
        if task is not None:
            start_xyz = np.asarray(task["object_position"], float).round(4).tolist()

        steps_max = int(round((s.episode_s or self.contract.episode_s) / self.period))
        frames = {cam: deque(maxlen=spec.image_history) for cam in spec.cameras}
        prev_applied, prev_gripper = np.zeros(3), 1.0
        if not self._warm:
            # The first calls of a TorchScript module are slow. Made inside the loop they
            # would delay the first command and bunch the next one up against it, which
            # the robot's speed limit (wall-clock) then shortens.
            obs = robot.get_observation()
            tool = np.array([obs["ee.x"], obs["ee.y"], obs["ee.z"]])
            obj0 = None if not spec.privileged_keys else (np.asarray(start_xyz, float) if start_xyz is not None else tool)
            scratch = {cam: deque(maxlen=spec.image_history) for cam in spec.cameras}
            with torch.no_grad():
                for _ in range(3):
                    self.policy(self._inputs(obs, prev_applied, prev_gripper, scratch, obj0, shelf))
            self._warm = True
        before, t0, held, success, aborted, step = dict(robot.counters()), time.perf_counter(), 0, None, "", 0
        last = dict(before)
        # Commands go out one control period apart, never closer: the robot's speed limit
        # is on wall-clock time, so a command sent early is shortened. Each observation is
        # taken as late as the last step's compute time allows before its command is due.
        last_send, compute = None, 0.0
        try:
            for step in range(steps_max):
                t_step = time.perf_counter()
                obs = robot.get_observation()
                task = self._task_state()
                obj = None
                if s.privileged == "task_state":
                    obj = np.asarray(task["object_position"], float)
                elif tracker is not None:
                    obj = tracker.update([obs["ee.x"], obs["ee.y"], obs["ee.z"]], obs["gripper.pos"], prev_gripper)
                with torch.no_grad():
                    action = self.policy(self._inputs(obs, prev_applied, prev_gripper, frames, obj, shelf))
                a = np.asarray(action.detach().cpu(), dtype=float).reshape(-1)
                if not np.all(np.isfinite(a)):
                    raise RuntimeError(f"policy returned a non-finite action {a}")
                command = {"delta_x": a[0], "delta_y": a[1], "delta_z": a[2]}
                gripper = float(np.clip(round(a[3]), 0, 2)) if self.use_gripper and a.size > 3 else 1.0
                if self.use_gripper:
                    command["gripper"] = gripper
                compute = time.perf_counter() - t_step
                if last_send is not None:
                    precise_sleep(max(last_send + self.period - time.perf_counter(), 0.0))
                t_send = time.perf_counter()
                applied = robot.send_action(command)
                prev_applied = np.array([applied["delta_x"], applied["delta_y"], applied["delta_z"]], float)
                prev_gripper = gripper
                now = dict(robot.counters())
                row = {"episode": episode, "step": step, "t_s": round(t_step - t0, 4),
                       "period_s": "" if last_send is None else round(t_send - last_send, 4),
                       "latency_s": round(t_send - t_step, 4),
                       **{f"obs.{k}": obs[k] for k in spec.state_keys},
                       "action.x": a[0], "action.y": a[1], "action.z": a[2], "action.gripper": gripper,
                       "applied.x": prev_applied[0], "applied.y": prev_applied[1], "applied.z": prev_applied[2],
                       **{f"d.{k}": now[k] - last[k] for k in now}}
                if obj is not None:
                    row.update({"object.x": obj[0], "object.y": obj[1], "object.z": obj[2]})
                last = now
                if s.success == "task_state" and task is not None:
                    released = obs["gripper.pos"] < 0.5 * (self.contract.command_path["gripper_open_position"]
                                                           + self.contract.command_path["gripper_close_position"])
                    held = held + 1 if (task["on_shelf"] and released) else 0
                    if held >= s.success_hold_steps:
                        success = True
                last_send = t_send
                self.steps_log.write(row)
                if success:
                    break
                precise_sleep(max(last_send + self.period - compute - time.perf_counter(), 0.0))
        except KeyboardInterrupt:
            aborted = "operator"
            raise
        except Exception as e:  # stale data, a dead driver, a bad action: stop the arm first
            aborted = f"{type(e).__name__}: {e}"
            logger.error(f"Episode {episode} aborted: {aborted}")
        finally:
            try:
                robot.hold("episode end")
            except Exception as e:
                logger.error(f"Hold failed: {e}")
        if s.success == "task_state" and success is None and not aborted:
            success = False
        if s.success == "operator" and not aborted:
            answer = self.ask(f"Episode {episode}: success? [y/n] ").strip().lower()
            success = answer.startswith("y")
        after = robot.counters()
        counters = {k: after[k] - before[k] for k in after}
        self.episodes_log.write({
            "episode": episode, "grid_index": "" if grid_index is None else grid_index,
            "object_start": "" if start_xyz is None else json.dumps(list(start_xyz)),
            "success": "" if success is None else int(success), "steps": step + 1,
            "wall_time_s": round(time.perf_counter() - t0, 2), "aborted": aborted, **counters,
        })
        return EpisodeResult(episode, success, step + 1, aborted, counters)

    def run(self) -> list[EpisodeResult]:
        results = []
        marks, grid = self.settings.marks, self.contract.evaluation_grid
        for ep in range(self.settings.episodes):
            mark = (marks[ep % len(marks)] if marks else ep % len(grid)) if grid else None
            results.append(self.run_episode(ep, grid_index=mark))
            if results[-1].aborted:
                print(f"Stopping after episode {ep}: {results[-1].aborted}")
                break
        scored = [r for r in results if r.success is not None]
        if scored:
            n, k = len(scored), sum(bool(r.success) for r in scored)
            print(f"\n{k}/{n} successes ({100 * k / n:.0f}%)")
        return results

    def close(self) -> None:
        self.steps_log.close()
        self.episodes_log.close()


def load_policy(policy_dir: str | Path, device: str = "cpu"):
    """(contract, TorchScript policy, policy path) from an export directory."""
    policy_dir = Path(policy_dir)
    contract = Contract.load(policy_dir / "contract.json")
    path = policy_dir / contract.policy_file
    policy = torch.jit.load(str(path), map_location=device).eval()
    return contract, policy, path


def check_policy_output(contract: Contract, policy: Callable, device: str = "cpu") -> None:
    """Call the policy once on blank inputs of the contract's shapes: it must return one
    finite number per action key."""
    spec = contract.observation
    inputs = {"state": torch.zeros(1, contract.state_dim, device=device)}
    if spec.privileged_keys:
        inputs["privileged"] = torch.zeros(1, len(spec.privileged_keys), device=device)
    for cam, cam_spec in spec.cameras.items():
        inputs[f"image.{cam}"] = torch.zeros(1, spec.image_history, *cam_spec.resize, 3, dtype=torch.uint8, device=device)
    with torch.no_grad():
        out = policy(inputs)
    want = (1, len(contract.action_keys))
    if tuple(out.shape) != want or not bool(torch.isfinite(out).all()):
        raise ContractMismatch(f"the policy returned shape {tuple(out.shape)} on blank inputs; the contract's action keys "
                               f"{contract.action_keys} need {want}, all finite")


def check_settings(contract: Contract, settings: RunnerSettings, robot) -> None:
    """The runner's settings against the contract and the robot: everything an episode
    would otherwise find out after the arm has gone to the reset pose."""
    spec, s = contract.observation, settings
    if s.privileged not in ("none", "task_state", "known_start"):
        raise ValueError(f"privileged is 'none', 'task_state' or 'known_start', not '{s.privileged}'")
    if s.success not in ("none", "task_state", "operator"):
        raise ValueError(f"success is 'none', 'task_state' or 'operator', not '{s.success}'")
    if s.privileged != "none" and not spec.privileged_keys:
        raise ValueError("privileged inputs requested but the contract has no privileged_keys")
    if spec.privileged_keys and s.privileged == "none":
        raise ValueError("this policy needs privileged inputs: pass --runner.privileged=task_state or known_start")
    simulated = callable(getattr(getattr(robot, "backend", None), "task_state", None))
    if not simulated and "task_state" in (s.privileged, s.success):
        raise ValueError("privileged=task_state and success=task_state need a backend with task_state() (the Genesis backend)")
    if s.privileged == "known_start" and not contract.evaluation_grid:
        raise ValueError("privileged=known_start needs an evaluation grid in the contract")
    if spec.privileged_keys and not simulated and "shelf_top" not in contract.start_region:
        raise ValueError("the contract's start_region has no shelf_top to tell the policy")
    if any(m < 0 or m >= len(contract.evaluation_grid) for m in s.marks):
        raise ValueError(f"marks {s.marks}: the contract's evaluation grid has {len(contract.evaluation_grid)} marks")


def check_before_connecting(contract: Contract, policy: Callable, robot, robot_cfg, policy_path, settings: RunnerSettings) -> list[str]:
    """Everything that can refuse a run, checked while nothing has moved (connecting may
    home the arm). Returns the accepted differences, for the log."""
    if settings.accept_mismatch and not str(robot_cfg.type).endswith("_fake"):
        raise ContractMismatch(f"accept_mismatch {settings.accept_mismatch} on robot type '{robot_cfg.type}': differences from "
                               "the contract are accepted on the fake arm only")
    require_no_homing_on_connect(robot_cfg)
    urdf = robot_cfg.urdf_path
    if urdf is None:
        from lerobot_backends.ros2.workspace_guard import gen3_lite_urdf

        urdf = gen3_lite_urdf()
    accepted = require_match(contract, robot_cfg, urdf, robot.state_keys, policy_path, settings.accept_mismatch)
    check_policy_output(contract, policy, settings.device)
    check_settings(contract, settings, robot)
    return accepted


def start(cfg: "RunnerCliConfig", run_dir: str | Path, make_robot: Callable | None = None, ask: Callable[[str], str] = input) -> list[EpisodeResult]:
    """Load, check, connect, run, disconnect. The checks come before the connection."""
    from hilserl_gen3_lite.run_logging import git_state

    if make_robot is None:
        from lerobot.robots import make_robot_from_config as make_robot
    contract, policy, path = load_policy(cfg.policy_dir, cfg.runner.device)
    robot = make_robot(cfg.robot)
    accepted = check_before_connecting(contract, policy, robot, cfg.robot, path, cfg.runner)
    for a in accepted:
        print(f"RUNNING WITH A KNOWN DIFFERENCE FROM THE CONTRACT: {a}", flush=True)
    print(f"Contract {contract.content_hash()[:12]} matches the robot. Task {contract.task}, "
          f"{cfg.runner.episodes} episodes of {cfg.runner.episode_s or contract.episode_s} s.", flush=True)
    if cfg.runner.check_only:
        print("Check only: the robot was not connected and nothing moved.", flush=True)
        return []
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / "run_meta.json").write_text(json.dumps({
        "contract_hash": contract.content_hash(), "accepted_mismatches": accepted, "policy_dir": str(cfg.policy_dir), "robot_type": cfg.robot.type,
        "git": git_state(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "settings": cfg.runner.__dict__,
    }, indent=2, default=str))
    robot.connect()
    try:
        runner = PolicyRunner(robot, contract, policy, run_dir, cfg.runner, ask=ask)
        try:
            return runner.run()
        finally:
            runner.close()
            print(f"robot limit counters: {robot.counters()}")
    finally:
        robot.disconnect()


# ---------------------------------------------------------------------- command line


@dataclass
class RunnerCliConfig:
    robot: RobotConfig
    policy_dir: str = ""
    runner: RunnerSettings = field(default_factory=RunnerSettings)


def main() -> None:
    from lerobot.configs import parser

    from hilserl_gen3_lite.settings import pop_run_settings, require_motion_confirmation

    run_settings, sys.argv = pop_run_settings()
    import lerobot_robot_ros  # noqa: F401  (registers the robot types before parsing)

    @parser.wrap()
    def cli(cfg: RunnerCliConfig) -> None:
        logging.basicConfig(level=logging.INFO)
        if not cfg.policy_dir:
            raise SystemExit("Pass --policy_dir=<directory with contract.json and the policy file>.")
        if not cfg.runner.check_only:  # a check connects to nothing: start() returns before robot.connect()
            if not run_settings.dir:
                raise SystemExit("Pass --run.dir=runs/<name>.")
            require_motion_confirmation(cfg.robot, run_settings)
        start(cfg, run_settings.dir)

    cli()


if __name__ == "__main__":
    main()

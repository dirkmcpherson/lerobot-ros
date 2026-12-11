"""Does the training scene's robot move the way the real one did? (plan, gate G3, judged
on the simulator that trains.) No GPU: the robot alone on MuJoCo's CPU engine.

    python -m mjlab_gen3_lite.real2sim recordings/sysid_streaming_a.npz recordings/sysid_streaming_b.npz \
        --validate recordings/replay_streaming_*.npz \
        --gripper recordings/gripper_empty_a.npz [--fit]

``sim2real_gen3_lite.sysid.fit`` fits a second-order model of the arm to the recordings.
The training scene does not use that model: its arm is the restock MuJoCo model's
position actuators behind the emulated trajectory controller. This module replays the
recorded joint commands, at their recorded times, through exactly that, and reports the
tool-position error against the joints the real arm reported. Same gate: 95th percentile
under 5 mm.

``--fit`` searches for the per-joint damping scale (the lag behind a moving command) and
the finger damping scale (the gripper's speed) that fit best, and prints them for
``assets.ARM_DAMPING_SCALE`` and ``assets.FINGER_DAMPING_SCALE``. Without it, the scene's
current calibration is checked.

The controller mode replayed is the one the scene trains under (segments start from the
previous desired state, linear), which is what the real controller does under the
streaming yaml. Recordings made under the stock yaml are replayed with ``--start measured``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim2real_gen3_lite.control_model import TrajectoryConfig, TrajectoryController
from sim2real_gen3_lite.control_model.kinematics import ChainKinematics
from sim2real_gen3_lite.sysid.recording import load

from . import assets

GATE_TOOL_ERROR_M = 0.005
URDF = str(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "gen3_lite.urdf")
EXCITED_RAD = 0.03  # a joint whose commands span less than this is not fitted


class Robot:
    """The scene's arm and gripper, compiled for the CPU, with the indices the replays need."""

    def __init__(self, arm_damping_scale=None, finger_damping_scale: float | None = None, dt: float = assets.PHYSICS_DT,
                 object_size: tuple[float, float] | None = None):
        spec = assets.robot_spec(arm_damping_scale, finger_damping_scale)
        if object_size is not None:
            _add_free_cylinder(spec, *object_size)
        self.model = m = spec.compile()
        m.opt.timestep = dt
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # as mjlab steps the scene
        m.opt.cone, m.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
        self.dt = dt
        act_of = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        arm, fingers = [m.joint(n).id for n in assets.ARM_JOINTS], [m.joint(n).id for n in assets.FINGER_JOINTS]
        self.arm_q, self.arm_v = np.array([m.jnt_qposadr[j] for j in arm]), np.array([m.jnt_dofadr[j] for j in arm])
        self.arm_act = np.array([act_of[j] for j in arm])
        self.finger_q, self.finger_v = np.array([m.jnt_qposadr[j] for j in fingers]), np.array([m.jnt_dofadr[j] for j in fingers])
        self.finger_act = np.array([act_of[j] for j in fingers])
        self._arm_damping, self._finger_damping = m.dof_damping[self.arm_v].copy(), m.dof_damping[self.finger_v].copy()

    def scale_damping(self, arm=None, finger: float | None = None) -> None:
        """Multiply the damping this robot was built with (not cumulative)."""
        if arm is not None:
            self.model.dof_damping[self.arm_v] = self._arm_damping * np.asarray(arm, float)
        if finger is not None:
            self.model.dof_damping[self.finger_v] = self._finger_damping * float(finger)

    def lag_s(self) -> np.ndarray:
        """Each arm joint's lag behind a steadily moving command: damping over actuator gain."""
        return self.model.dof_damping[self.arm_v] / self.model.actuator_gainprm[self.arm_act, 0]

    def data(self, arm_q, gripper: float = 0.0) -> mujoco.MjData:
        d = mujoco.MjData(self.model)
        fingers = assets.driver_to_model_gripper(gripper)
        d.qpos[self.arm_q], d.qpos[self.finger_q] = arm_q, fingers
        d.ctrl[self.arm_act], d.ctrl[self.finger_act] = arm_q, fingers
        mujoco.mj_forward(self.model, d)
        return d

    def gripper_value(self, d: mujoco.MjData) -> float:
        return float(assets.GRIPPER_MODEL_OPEN - d.qpos[self.finger_q[0]])


def _add_free_cylinder(spec: mujoco.MjSpec, radius: float, height: float, sides: int = 24) -> None:
    """T1's object (the same prism and contact values as ``assets.object_spec``), free in the robot's model."""
    src = assets.object_spec("prism", sides, radius=radius, height=height)
    geom = src.geom("object_geom")
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="object_free")
    mesh = src.mesh("object_prism")
    spec.add_mesh(name="object_prism", uservert=list(mesh.uservert))
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="object_prism", name="object_geom", mass=float(geom.mass),
                  contype=1, conaffinity=3, condim=3, friction=tuple(geom.friction), solref=tuple(geom.solref))


# ---------------------------------------------------------------------- the arm


def replay_arm(robot: Robot, rec: dict, start: str = "desired", interpolation: str = "linear",
               delay_s: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time grid, simulated joints and the real arm's joints on it, (N,), (N, 6), (N, 6)."""
    dt, m = robot.dt, robot.model
    t, q = rec["state_t"], rec["state_q"]
    before = q[t <= 0.0]
    q0 = before[-5:].mean(axis=0) if len(before) else q[0]
    grid = np.arange(0.0, min(float(t[-1]), float(rec["cmd_t"][-1]) + 1.0), dt)
    real = np.stack([np.interp(grid, t, q[:, j]) for j in range(q.shape[1])], axis=1)
    d = robot.data(q0)
    traj = TrajectoryController(TrajectoryConfig(float(rec["meta"]["action_time_s"]), start, interpolation), 1, len(q0), dtype=torch.float64)
    traj.reset(torch.tensor(q0)[None])
    # A command sent at time t is held by the controller from the next step on.
    arrivals = {int(s): k for k, s in enumerate(np.clip(np.ceil(rec["cmd_t"] / dt).astype(int), 0, len(grid) - 1))}
    pending = [q0.copy()] * (int(round(delay_s / dt)) + 1)
    sim = np.empty_like(real)
    for i in range(len(grid)):
        k = arrivals.get(i)
        if k is not None:
            traj.set_goal(torch.tensor(rec["cmd_q"][k])[None], torch.tensor(d.qpos[robot.arm_q])[None], torch.tensor(d.qvel[robot.arm_v])[None])
        pending = [traj.advance(dt)[0][0].numpy(), *pending[:-1]]
        d.ctrl[robot.arm_act] = pending[-1]
        mujoco.mj_step(m, d)
        sim[i] = d.qpos[robot.arm_q]
    return grid, sim, real


def kinematics(rec: dict) -> ChainKinematics:
    return ChainKinematics(URDF, rec["meta"]["arm_joints"], "tool_frame", dtype=torch.float64)


def arm_error(robot: Robot, recordings: list[dict], names: list[str] | None = None, **replay) -> list[dict]:
    """Per recording: tool-position error of the scene's arm against the real one."""
    kin, out = kinematics(recordings[0]), []
    for i, rec in enumerate(recordings):
        _, sim, real = replay_arm(robot, rec, **replay)
        e = torch.linalg.norm(kin.fk(torch.tensor(sim))[0] - kin.fk(torch.tensor(real))[0], dim=-1).numpy()
        out.append({"name": names[i] if names else f"recording_{i}", "kind": rec["meta"].get("kind", ""),
                    "rms_m": float(np.sqrt((e**2).mean())), "p95_m": float(np.quantile(e, 0.95)), "max_m": float(e.max()),
                    "joint_rms_deg": np.degrees(np.sqrt(((sim - real) ** 2).mean(axis=0))).round(3).tolist(),
                    "passes_gate": bool(np.quantile(e, 0.95) < GATE_TOOL_ERROR_M)})
    return out


def fit_arm_damping(recordings: list[dict], rounds: int = 2, **replay) -> np.ndarray:
    """Per-joint multiplier on the restock model's joint damping that best reproduces the
    recordings. Joints are fitted independently (each one's error under a shared scale),
    coarse grid first; a joint the recordings barely move gets the median of the others."""
    robot = Robot(arm_damping_scale=(1.0,) * 6)

    def joint_sse(scales: np.ndarray) -> np.ndarray:
        robot.scale_damping(arm=scales)
        total = np.zeros(6)
        for rec in recordings:
            _, sim, real = replay_arm(robot, rec, **replay)
            total += ((sim - real) ** 2).sum(axis=0)
        return total

    def best_of(candidates: list[np.ndarray]) -> np.ndarray:
        sse = np.stack([joint_sse(c) for c in candidates])  # (C, 6)
        return np.stack(candidates)[sse.argmin(axis=0), np.arange(6)]

    best = best_of([np.full(6, s) for s in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4)])
    for factors in ((0.8, 0.9, 1.0, 1.1, 1.25), (0.93, 0.97, 1.0, 1.03, 1.07))[:rounds]:
        best = best_of([best * f for f in factors])
    span = np.max([np.ptp(rec["cmd_q"], axis=0) for rec in recordings], axis=0)
    excited = span > EXCITED_RAD
    if excited.any() and not excited.all():
        best[~excited] = np.median(best[excited])
    return best.round(3)


# ---------------------------------------------------------------------- the gripper


def replay_gripper(robot: Robot, rec: dict, open_rest: float = assets.GRIPPER_OPEN_REST,
                   closed_stop: float = assets.GRIPPER_CLOSED_STOP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time grid, the scene's gripper reading and the real one, for a recording in which
    the gripper opens and closes on nothing."""
    dt, m = robot.dt, robot.model
    t, g, ct, cg = (np.asarray(rec[k], float) for k in ("state_t", "state_gripper", "cmd_t", "cmd_gripper"))
    grid = np.arange(0.0, float(t[-1]), dt)
    real = np.interp(grid, t, g)
    start = float(np.clip(g[0], 0.0, 0.85))
    d = robot.data(rec["state_q"][0], start)
    k = np.searchsorted(ct, grid, side="right") - 1  # the last command sent by each step
    sim = np.empty_like(real)
    for i in range(len(grid)):
        d.ctrl[robot.finger_act] = assets.driver_to_model_gripper(start if k[i] < 0 else float(cg[k[i]]))
        mujoco.mj_step(m, d)
        sim[i] = assets.gripper_reading(robot.gripper_value(d), open_rest, closed_stop)
    return grid, sim, real


def gripper_error(robot: Robot, recordings: list[dict], names: list[str] | None = None) -> list[dict]:
    out = []
    for i, rec in enumerate(recordings):
        _, sim, real = replay_gripper(robot, rec)
        e = np.abs(sim - real)
        out.append({"name": names[i] if names else f"recording_{i}", "rms": float(np.sqrt((e**2).mean())), "max": float(e.max())})
    return out


def gripper_speed(robot: Robot) -> float:
    """Driver units per second in the middle of an empty close."""
    d = robot.data(np.zeros(6), 0.0)
    d.ctrl[robot.finger_act] = assets.driver_to_model_gripper(0.85)
    marks: dict[float, float] = {}
    for i in range(int(10.0 / robot.dt)):
        mujoco.mj_step(robot.model, d)
        v = robot.gripper_value(d)
        for level in (0.2, 0.6):
            if level not in marks and v >= level:
                marks[level] = (i + 1) * robot.dt
        if len(marks) == 2:
            return 0.4 / (marks[0.6] - marks[0.2])
    raise RuntimeError("the gripper did not close within 10 s")


def fit_finger_damping(recordings: list[dict]) -> float:
    """Multiplier on the restock model's finger damping that best reproduces empty closes and opens."""
    robot = Robot(finger_damping_scale=1.0)

    def sse(scale: float) -> float:
        robot.scale_damping(finger=scale)
        return sum(float(((s - r) ** 2).sum()) for _, s, r in (replay_gripper(robot, rec) for rec in recordings))

    best = min((0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 1.0), key=sse)
    for step in (0.1, 0.03):
        best = min((best * (1 + f * step) for f in (-2, -1, 0, 1, 2)), key=sse)
    return round(best, 3)


def held_reading(radius: float, height: float, overlap_m: float = 0.03, hold_s: float = 3.0) -> dict:
    """Close the scene's gripper on a free cylinder the fingers overlap by ``overlap_m``
    from its top (how the real one was held on 9 Dec 2026), without gravity, and return the reading it
    stops at and how it got there."""
    from sim2real_gen3_lite.t1_task import TOP_DOWN

    robot = Robot(object_size=(radius, height))
    m = robot.model
    m.opt.gravity[:] = 0.0
    d = robot.data(np.array(TOP_DOWN), 0.0)
    tips = np.stack([d.site_xpos[m.site(f"{side}_fingertip").id] for side in ("right", "left")])
    adr = m.jnt_qposadr[m.joint("object_free").id]
    d.qpos[adr : adr + 3] = tips.mean(axis=0) + np.array([0.0, 0.0, overlap_m - height / 2])
    d.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
    d.ctrl[robot.finger_act] = assets.driver_to_model_gripper(0.85)
    out = {}
    for i in range(int(hold_s / robot.dt)):
        mujoco.mj_step(m, d)
        for mark in (0.4, 1.0, hold_s):
            if i + 1 == int(round(mark / robot.dt)):
                out[mark] = round(robot.gripper_value(d), 4)
    return {"reading": out[hold_s], "profile": out}


# ---------------------------------------------------------------------- command line


def _lines(title: str, rows: list[dict]) -> list[str]:
    return [title] + [f"  {r['name']:28s} tool error RMS {r['rms_m'] * 1000:5.2f} mm, 95th percentile {r['p95_m'] * 1000:5.2f} mm, "
                      f"max {r['max_m'] * 1000:5.2f} mm: {'PASS' if r['passes_gate'] else 'FAIL'}" for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recordings", nargs="+", help="excitation recordings (fitted to with --fit)")
    ap.add_argument("--validate", nargs="*", default=[], help="recordings only predicted (teacher replays)")
    ap.add_argument("--gripper", nargs="*", default=[], help="recordings of the gripper opening and closing on nothing")
    ap.add_argument("--start", default="desired", choices=("desired", "measured"))
    ap.add_argument("--fit", action="store_true", help="search for the damping scales instead of checking the scene's")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    recs, val, grip = ([load(p) for p in paths] for paths in (args.recordings, args.validate, args.gripper))
    stem = lambda paths: [Path(p).stem for p in paths]  # noqa: E731
    result: dict = {"start": args.start}
    if args.fit:
        arm_scale = fit_arm_damping(recs, start=args.start)
        finger_scale = fit_finger_damping(grip) if grip else assets.FINGER_DAMPING_SCALE
        print(f"Fitted: ARM_DAMPING_SCALE = {tuple(float(v) for v in arm_scale)}"
              + (f", FINGER_DAMPING_SCALE = {finger_scale}" if grip else ""))
    else:
        arm_scale, finger_scale = assets.ARM_DAMPING_SCALE, assets.FINGER_DAMPING_SCALE
        print(f"Checking the scene's calibration: ARM_DAMPING_SCALE = {arm_scale}, FINGER_DAMPING_SCALE = {finger_scale}")
    robot = Robot(arm_scale, finger_scale)
    result.update(arm_damping_scale=[float(v) for v in arm_scale], finger_damping_scale=float(finger_scale),
                  lag_ms=(robot.lag_s() * 1000).round(1).tolist(), gripper_speed=round(gripper_speed(robot), 3))
    print(f"  arm lag behind a moving command, per joint (ms): {result['lag_ms']}")
    print(f"  gripper speed: {result['gripper_speed']} driver units/s")
    result["excitation"] = arm_error(robot, recs, stem(args.recordings), start=args.start)
    print("\n".join(_lines("Excitation recordings:", result["excitation"])))
    if val:
        result["validation"] = arm_error(robot, val, stem(args.validate), start=args.start)
        print("\n".join(_lines("Recordings not fitted to:", result["validation"])))
    if grip:
        result["gripper"] = gripper_error(robot, grip, stem(args.gripper))
        for r in result["gripper"]:
            print(f"  gripper, {r['name']}: reading differs by RMS {r['rms']:.3f}, at most {r['max']:.3f} (driver units)")
    rows = result["excitation"] + result.get("validation", [])
    result["passes_gate"] = all(r["passes_gate"] for r in rows)
    print(f"Gate (95th percentile tool error under {GATE_TOOL_ERROR_M * 1000:.0f} mm on every recording): {'PASS' if result['passes_gate'] else 'FAIL'}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
        print(f"Wrote {args.out}")
    raise SystemExit(0 if result["passes_gate"] else 1)


if __name__ == "__main__":
    main()

"""Fit the arm model to recordings made by ``sysid.record`` (plan, gate G3). No hardware.

    python -m sim2real_gen3_lite.sysid.fit recordings/sysid_stock_a.npz recordings/sysid_stock_b.npz \
        --urdf tests/fixtures/gen3_lite.urdf --out config/sim2real/sysid_stock.json

For each of the four trajectory-controller modes (segment start: previous desired or
measured state; interpolation: linear or cubic) it replays the recorded joint commands,
at their recorded times, through ``TrajectoryController`` and ``ActuatorModel`` and fits
a delay, natural frequency and damping ratio per joint to the recorded joint positions.
The mode with the lowest error on the fitting part wins. The last ``held_out`` fraction
of every recording (the pseudo-random part of the plan) is not used for fitting; the
gate is the tool-position error there.

The delay it finds includes the delay of the joint-state stream itself. That is the
right quantity for training: the policy sees the arm through the same stream.

Output: the chosen mode and parameters, the error of every mode, and randomization
ranges for training (the fitted values, widened by the spread between recordings and by
a floor).
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..control_model.kinematics import ChainKinematics
from ..control_model.trajectory import (
    INTERPOLATIONS,
    START_MODES,
    ActuatorConfig,
    ActuatorModel,
    TrajectoryConfig,
    TrajectoryController,
)
from .recording import load

F64 = torch.float64
GATE_TOOL_ERROR_M = 0.005
EXCITED_RAD = 0.03  # a joint whose commands span less than this is not fitted
AMBIGUOUS = 1.2  # modes whose error is within this factor of the best are not told apart


@dataclass
class Segment:
    """One recording on a fixed time grid."""

    cmd_step: np.ndarray  # (K,) grid index at which each command arrives
    cmd_q: torch.Tensor  # (K, n)
    measured: torch.Tensor  # (N, n) joint positions on the grid
    q0: torch.Tensor  # (n,)
    fit_mask: torch.Tensor  # (N,) bool
    action_time_s: float
    dt: float
    name: str = ""


def prepare(rec: dict, dt: float = 0.002, held_out: float = 0.3, name: str = "") -> Segment:
    t, q = rec["state_t"], rec["state_q"]
    t_end = min(float(t[-1]), float(rec["cmd_t"][-1]) + 1.0)
    grid = np.arange(0.0, t_end, dt)
    measured = np.stack([np.interp(grid, t, q[:, j]) for j in range(q.shape[1])], axis=1)
    before = q[t <= 0.0]
    q0 = before[-5:].mean(axis=0) if len(before) else q[0]
    # A command sent at time t is held by the controller from the next grid step on.
    cmd_step = np.clip(np.ceil(rec["cmd_t"] / dt).astype(int), 0, len(grid) - 1)
    split = rec["cmd_t"][int(len(rec["cmd_t"]) * (1.0 - held_out))]
    return Segment(cmd_step, torch.tensor(rec["cmd_q"], dtype=F64), torch.tensor(measured, dtype=F64),
                   torch.tensor(q0, dtype=F64), torch.tensor(grid < split), float(rec["meta"]["action_time_s"]), dt, name)


def simulate(seg: Segment, start: str, interpolation: str, delay, freq, zeta) -> torch.Tensor:
    """Predicted joint positions (B, N, n) for B parameter candidates.

    ``delay``, ``freq`` and ``zeta`` are (B, n) or broadcastable to it.
    """
    n = seg.cmd_q.shape[1]
    delay, freq, zeta = (torch.as_tensor(v, dtype=F64) for v in (delay, freq, zeta))
    b = max(v.shape[0] if v.dim() == 2 else 1 for v in (delay, freq, zeta))
    traj = TrajectoryController(TrajectoryConfig(seg.action_time_s, start, interpolation), b, n, dtype=F64)
    act = ActuatorModel(ActuatorConfig(), b, n, seg.dt, dtype=F64)
    act.set_parameters(delay, freq, zeta)
    q0 = seg.q0.expand(b, n)
    act.reset(q0)
    traj.reset(q0)
    out = torch.empty(b, len(seg.measured), n, dtype=F64)
    arrivals: dict[int, int] = {int(s): k for k, s in enumerate(seg.cmd_step)}  # the last command wins a tie
    for i in range(len(seg.measured)):
        k = arrivals.get(i)
        if k is not None:
            traj.set_goal(seg.cmd_q[k].expand(b, n), act.q, act.v)
        des, _ = traj.advance(seg.dt)
        out[:, i] = act.step(des)[0]
    return out


def _errors(segments: list[Segment], start: str, interpolation: str, delay, freq, zeta) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean squared joint error (B, n) on the fitting part and on the held-out part."""
    fit_se = held_se = 0.0
    fit_n = held_n = 0
    for seg in segments:
        err = (simulate(seg, start, interpolation, delay, freq, zeta) - seg.measured.unsqueeze(0)) ** 2
        fit_se = fit_se + err[:, seg.fit_mask].sum(dim=1)
        held_se = held_se + err[:, ~seg.fit_mask].sum(dim=1)
        fit_n += int(seg.fit_mask.sum())
        held_n += int((~seg.fit_mask).sum())
    return fit_se / max(fit_n, 1), held_se / max(held_n, 1)


DELAYS = np.arange(0.0, 0.1601, 0.02)
FREQS = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0])
ZETAS = np.array([0.5, 0.7, 1.0, 1.4])


def fit_mode(segments: list[Segment], start: str, interpolation: str, rounds: int = 3) -> dict:
    """Best per-joint (delay, freq, zeta) for one controller mode: a coarse grid, then
    grids that shrink around each joint's best (joints are independent given the mode)."""
    n = segments[0].cmd_q.shape[1]
    grid = np.array(list(itertools.product(DELAYS, FREQS, ZETAS)))  # (B, 3)
    cand = torch.tensor(grid).unsqueeze(1).expand(-1, n, -1)  # (B, n, 3)
    fit, _ = _errors(segments, start, interpolation, cand[..., 0], cand[..., 1], cand[..., 2])
    best = cand[fit.argmin(dim=0), torch.arange(n)]  # (n, 3)
    span = torch.tensor([0.02, 0.35, 0.3], dtype=F64)  # delay +- s, freq and zeta as log-ratios
    for _ in range(rounds):
        offs = torch.tensor(list(itertools.product([-1.0, -0.5, 0.0, 0.5, 1.0], repeat=3)), dtype=F64)  # (125, 3)
        cand = torch.empty(len(offs), n, 3, dtype=F64)
        cand[..., 0] = (best[:, 0] + offs[:, None, 0] * span[0]).clamp(0.0, 0.3)
        cand[..., 1] = best[:, 1] * torch.exp(offs[:, None, 1] * span[1])
        cand[..., 2] = (best[:, 2] * torch.exp(offs[:, None, 2] * span[2])).clamp(0.3, 3.0)
        fit, _ = _errors(segments, start, interpolation, cand[..., 0], cand[..., 1], cand[..., 2])
        best = cand[fit.argmin(dim=0), torch.arange(n)]
        span = span / 2
    # A joint the plan barely moved says nothing about its response: give it the median
    # of the joints that did move.
    moved = torch.stack([seg.cmd_q.max(dim=0).values - seg.cmd_q.min(dim=0).values for seg in segments]).max(dim=0).values
    excited = moved > EXCITED_RAD
    if excited.any() and not excited.all():
        best[~excited] = best[excited].median(dim=0).values
    fit, held = _errors(segments, start, interpolation, best[None, :, 0], best[None, :, 1], best[None, :, 2])
    return {"start": start, "interpolation": interpolation, "delay_s": best[:, 0].tolist(),
            "natural_freq_hz": best[:, 1].tolist(), "damping_ratio": best[:, 2].tolist(),
            # Delay, bandwidth and damping trade off against each other in the fit. What the
            # recordings pin down is their sum, the lag behind a steady ramp.
            "lag_s": (best[:, 0] + 2 * best[:, 2] / (2 * torch.pi * best[:, 1])).tolist(),
            "excited": excited.tolist(),
            "fit_rms_deg": np.degrees(fit[0].sqrt().numpy()).tolist(),
            "held_out_rms_deg": np.degrees(held[0].sqrt().numpy()).tolist()}


def tool_error(segments: list[Segment], mode: dict, kin: ChainKinematics) -> dict:
    """Tool-position error of the fitted model, on the held-out parts."""
    errs = []
    for seg in segments:
        pred = simulate(seg, mode["start"], mode["interpolation"], torch.tensor([mode["delay_s"]]),
                        torch.tensor([mode["natural_freq_hz"]]), torch.tensor([mode["damping_ratio"]]))[0]
        held = ~seg.fit_mask
        errs.append(torch.linalg.norm(kin.fk(pred[held])[0] - kin.fk(seg.measured[held])[0], dim=-1))
    e = torch.cat(errs)
    return {"rms_m": float(e.pow(2).mean().sqrt()), "p95_m": float(e.quantile(0.95)), "max_m": float(e.max())}


def fit(recordings: list[dict], urdf_path: str, ee_link: str = "tool_frame", held_out: float = 0.3,
        names: list[str] | None = None) -> dict:
    names = names or [f"recording_{i}" for i in range(len(recordings))]
    if any(r["meta"].get("stream_velocities") for r in recordings):
        raise ValueError("a recording was made with stream_velocities on: the controller model here is for "
                         "positions-only goals, which is what gen3_lite_hil sends by default")
    segments = [prepare(r, held_out=held_out, name=n) for r, n in zip(recordings, names, strict=True)]
    arm = recordings[0]["meta"]["arm_joints"]
    kin = ChainKinematics(urdf_path, arm, ee_link, dtype=F64)
    modes = [fit_mode(segments, s, i) for s in START_MODES for i in INTERPOLATIONS]
    for m in modes:
        m["fit_rms_total_deg"] = float(np.sqrt(np.mean(np.square(m["fit_rms_deg"]))))
        m["held_out_tool_error"] = tool_error(segments, m, kin)
    lowest = min(m["fit_rms_total_deg"] for m in modes)
    # An arm slower than the 0.2 s segments smooths linear and cubic segments into nearly
    # the same motion: when two modes fit about equally, take the simpler one.
    close = [m for m in modes if m["fit_rms_total_deg"] <= AMBIGUOUS * lowest]
    best = min(close, key=lambda m: (m["interpolation"] != "linear", m["fit_rms_total_deg"]))

    def margin(same_start: bool) -> float:
        others = [m["fit_rms_total_deg"] for m in modes if m is not best and (m["start"] == best["start"]) == same_start]
        return round(min(others) / max(best["fit_rms_total_deg"], 1e-12), 3)
    # Spread between recordings: refit the chosen mode on each recording alone.
    singles = [fit_mode([s], best["start"], best["interpolation"]) for s in segments] if len(segments) > 1 else [best]

    def spread(key: str, floor_ratio: float, floor_abs: float = 0.0) -> list[float]:
        vals = np.array([s[key] for s in singles] + [best[key]])
        lo, hi = float(vals.min()), float(vals.max())
        centre = float(np.median(best[key]))
        return [round(max(min(lo, centre * (1 - floor_ratio) - floor_abs), 0.0), 4), round(max(hi, centre * (1 + floor_ratio) + floor_abs), 4)]

    err = best["held_out_tool_error"]
    return {
        "mode": {"start": best["start"], "interpolation": best["interpolation"]},
        # How clearly each choice was identified: the error of the best mode that differs
        # in that choice, over the chosen mode's. Near 1: the recordings cannot tell.
        "start_margin": margin(same_start=False),
        "interpolation_margin": margin(same_start=True),
        "per_joint": {**{k: [round(v, 5) for v in best[k]] for k in ("delay_s", "natural_freq_hz", "damping_ratio", "lag_s")},
                      "excited": best["excited"]},
        "held_out_tool_error": err,
        "gate_tool_error_m": GATE_TOOL_ERROR_M,
        "passes_gate": bool(err["p95_m"] < GATE_TOOL_ERROR_M),
        "randomization": {"delay_s": spread("delay_s", 0.25, 0.01), "natural_freq_hz": spread("natural_freq_hz", 0.25),
                          "damping_ratio": spread("damping_ratio", 0.2)},
        "modes": modes,
        "recordings": [{"name": s.name, "note": r["meta"].get("note", ""), "commands": int(len(r["cmd_t"])),
                        "limit_counters": r["meta"].get("counters", {})} for s, r in zip(segments, recordings, strict=True)],
        "action_time_s": segments[0].action_time_s,
        "gripper": merged_gripper_response(recordings),
    }


PROFILE_T = [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5]


def gripper_moves(rec: dict, min_travel: float = 0.15) -> list[dict]:
    """One entry per close or open command in the recording that moved the gripper.

    ``speed``: slope between 10% and 90% of the travel (joint units per second).
    ``delay_s``: from the command to the start of the motion (the 5% point, extrapolated
    back at that speed). ``stalled``: a close
    that stopped short of its target, which is the gripper holding an object;
    ``end`` is then the reading on that object. ``profile``: the reading at fixed times
    after the command, for comparing the shape of the response with a simulator's.
    """
    t, g, ct, cg = (np.asarray(rec[k], float) for k in ("state_t", "state_gripper", "cmd_t", "cmd_gripper"))
    if len(cg) < 2 or not np.isfinite(g).any() or not np.isfinite(cg).any():
        return []
    changes = [i + 1 for i in np.flatnonzero(np.abs(np.diff(cg)) > 0.05)]
    moves = []
    for n, i in enumerate(changes):
        end = ct[changes[n + 1]] if n + 1 < len(changes) else t[-1]
        sel = (t >= ct[i]) & (t < end) & np.isfinite(g)
        if sel.sum() < 10:
            continue
        ts, gs = t[sel], g[sel]
        final = float(np.median(gs[-5:]))
        travel = final - float(gs[0])
        if abs(travel) < min_travel:
            continue
        frac = (gs - gs[0]) / travel
        t05, t10, t90 = (float(ts[np.argmax(frac >= f)]) for f in (0.05, 0.10, 0.90))
        if t90 <= t10:
            continue
        closing = bool(cg[i] > cg[i - 1])
        speed = 0.8 * abs(travel) / (t90 - t10)
        moves.append({
            "closing": closing, "target": float(cg[i]), "start": float(gs[0]), "end": final,
            "speed": speed, "delay_s": max(t05 - float(ct[i]) - 0.05 * abs(travel) / speed, 0.0),
            "stalled": bool(closing and final < float(cg[i]) - 0.1),
            "profile": [round(float(np.interp(ct[i] + dt, ts, gs)), 4) if ct[i] + dt <= ts[-1] else None for dt in PROFILE_T],
        })
    return moves


def gripper_response(rec: dict) -> dict | None:
    """Summary of ``gripper_moves`` for one recording; None when the gripper did not move."""
    return summarize_gripper(gripper_moves(rec))


def summarize_gripper(moves: list[dict]) -> dict | None:
    if not moves:
        return None

    def median(values):
        return round(float(np.median(values)), 4) if len(values) else None

    free_close = [m for m in moves if m["closing"] and not m["stalled"]]
    stalled = [m for m in moves if m["stalled"]]
    opens = [m for m in moves if not m["closing"]]
    shape = (free_close or stalled)[0]["profile"] if (free_close or stalled) else None
    return {
        "closing_speed": median([m["speed"] for m in free_close or stalled]),
        "opening_speed": median([m["speed"] for m in opens]),
        "delay_s": median([m["delay_s"] for m in moves]),
        "moves": len(moves),
        "closed_reading": median([m["end"] for m in free_close]),
        "reading_on_object": median([m["end"] for m in stalled]),
        "reading_on_object_all": [round(m["end"], 4) for m in stalled],
        "closing_profile": {"t_s": PROFILE_T, "reading": shape},
    }


def merged_gripper_response(recordings: list[dict]) -> dict | None:
    return summarize_gripper([m for r in recordings for m in gripper_moves(r)])


def validate(result: dict, recordings: list[dict], urdf_path: str, ee_link: str = "tool_frame", names: list[str] | None = None) -> list[dict]:
    """Tool-position error of the fitted model on recordings it was not fitted to (replays
    of policy action sequences), over the whole of each."""
    mode = next(m for m in result["modes"] if (m["start"], m["interpolation"]) == (result["mode"]["start"], result["mode"]["interpolation"]))
    kin = ChainKinematics(urdf_path, recordings[0]["meta"]["arm_joints"], ee_link, dtype=F64)
    out = []
    for i, rec in enumerate(recordings):
        seg = prepare(rec, held_out=1.0, name=(names or [])[i] if names else f"validation_{i}")
        err = tool_error([seg], mode, kin)
        out.append({"name": seg.name, "kind": rec["meta"].get("kind", ""), "commands": int(len(rec["cmd_t"])), **err,
                    "passes_gate": bool(err["p95_m"] < GATE_TOOL_ERROR_M), "limit_counters": rec["meta"].get("counters", {})})
    return out


def describe(result: dict) -> str:
    lines = [" start     interp   fit RMS (deg)   held-out tool error p95 (mm)"]
    for m in sorted(result["modes"], key=lambda m: m["fit_rms_total_deg"]):
        lines.append(f" {m['start']:9s} {m['interpolation']:7s}  {m['fit_rms_total_deg']:9.4f}       {m['held_out_tool_error']['p95_m'] * 1000:8.2f}")
    pj, e = result["per_joint"], result["held_out_tool_error"]
    lines += [
        f"\nChosen: segments start from the {result['mode']['start']} state ({result['start_margin']:.2f}x the error "
        f"otherwise), {result['mode']['interpolation']} interpolation ({result['interpolation_margin']:.2f}x otherwise). "
        f"Below about {AMBIGUOUS}x the recordings do not tell the two apart.",
        f"  delay (ms)       {[round(v * 1000, 1) for v in pj['delay_s']]}",
        f"  natural freq Hz  {[round(v, 2) for v in pj['natural_freq_hz']]}",
        f"  damping ratio    {[round(v, 2) for v in pj['damping_ratio']]}",
        f"  lag on a ramp ms {[round(v * 1000, 1) for v in pj['lag_s']]}  (the well-identified quantity)",
        f"  joints excited   {pj['excited']}",
        f"Held-out tool error: RMS {e['rms_m'] * 1000:.2f} mm, 95th percentile {e['p95_m'] * 1000:.2f} mm, max {e['max_m'] * 1000:.2f} mm. "
        f"Gate (95th percentile under {result['gate_tool_error_m'] * 1000:.0f} mm): {'PASS' if result['passes_gate'] else 'FAIL'}",
    ]
    grip = result.get("gripper")
    if grip:
        lines.append(f"Gripper: closes at {grip['closing_speed']} and opens at {grip['opening_speed']} joint units/s, "
                     f"{grip['delay_s'] * 1000:.0f} ms after the command ({grip['moves']} moves). "
                     "The simulators: 0.40 (mjlab restock model), about 0.6 (Gazebo), about 2 (Genesis).")
        lines.append(f"  reading fully closed {grip['closed_reading']}; reading at {grip['closing_profile']['t_s']} s after "
                     f"a close command: {grip['closing_profile']['reading']}")
        if grip["reading_on_object"] is not None:
            lines.append(f"  reading closed on the object: {grip['reading_on_object']} (each: {grip['reading_on_object_all']}). "
                         "The simulators: 0.45 (mjlab), 0.48 (Genesis).")
        else:
            lines.append("  no close stopped short of its target, so the reading on the cylinder is not measured (record with --descend_cm).")
    else:
        lines.append("Gripper: no close or open moves in these recordings, so its speed is not measured.")
    for v in result.get("validation", []):
        lines.append(f"Validation on {v['name']} ({v['kind']}, {v['commands']} commands): tool error RMS {v['rms_m'] * 1000:.2f} mm, "
                     f"95th percentile {v['p95_m'] * 1000:.2f} mm, max {v['max_m'] * 1000:.2f} mm: {'PASS' if v['passes_gate'] else 'FAIL'}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--ee-link", default="tool_frame")
    ap.add_argument("--held-out", type=float, default=0.3)
    ap.add_argument("--gripper", nargs="*", default=[], help="recordings used only for the gripper (closing on the object)")
    ap.add_argument("--validate", nargs="*", default=[], help="recordings not fitted to, only predicted (replays)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    recordings = [load(p) for p in args.recordings]
    result = fit(recordings, args.urdf, args.ee_link, args.held_out, [Path(p).stem for p in args.recordings])
    if args.gripper:
        result["gripper"] = merged_gripper_response(recordings + [load(p) for p in args.gripper])
    if args.validate:
        result["validation"] = validate(result, [load(p) for p in args.validate], args.urdf, args.ee_link, [Path(p).stem for p in args.validate])
    facts = [r["meta"] for r in recordings]
    result["joint_states"] = {"rate_hz": [m.get("joint_state_rate_hz") for m in facts], "has_velocities": [m.get("joint_state_has_velocities") for m in facts]}
    print(describe(result))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
        print(f"Wrote {args.out}")
    raise SystemExit(0 if result["passes_gate"] else 1)


if __name__ == "__main__":
    main()

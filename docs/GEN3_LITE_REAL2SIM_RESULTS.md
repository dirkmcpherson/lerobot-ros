# Real-to-sim session on the Gen3 Lite: results, 9 Dec 2026

The session in `docs/GEN3_LITE_REAL2SIM_SESSION.md`, run on the robot machine by the
operator. It was the first time `gen3_lite_hil` drove the real arm. No learned policy ran.
Recordings are in `recordings/`, fits in `config/sim2real/sysid_stock.json` and
`sysid_streaming.json` (commit `1796456`).

## Bottom line

- **Gate G0 is done.** The arm runs under `gen3_lite_hil`; the facts are below.
- **Gate G3 passes under the streaming controller yaml and fails under the stock one.**
  Streaming: 95th percentile tool error 1.6 mm held out, 2.0 to 2.4 mm on the five teacher
  replays (gate 5 mm). Stock: 5.4 mm held out, 5.3 to 6.1 mm on the replays.
- **The real gripper closes at 1.52 joint units/s at a near-constant rate.** mjlab's is 3.8
  times too slow; Genesis's speed is close and its response shape is wrong.
- **The straight joint move from Kinova's home to the top-down reset pose is blocked by the
  workspace guard.** Every entry point that homes and then goes to the reset pose is
  affected, `policy_runner` included.
- **The table is 3.7 cm below the bottom of the arm's base.** The simulators put it level.

Recommended and not yet confirmed by the operator: run the arm on the streaming yaml from
now on.

## Bench and machine facts (G0)

| Fact | Value |
|---|---|
| Machine | Ubuntu 24.04.3, kernel 7.0.0-42, ROS 2 Jazzy, RTX 3080 (driver 595.99.02), 31 GB RAM, torch 2.11.0 |
| ros2_kortex | 0.2.5 (`1371ecc`) with local edits to 5 files; they change the Gazebo setup and pass a `gripper` parameter through |
| Driver launch | `ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=192.168.1.10 launch_rviz:=false`, so `gripper_max_velocity` 100, `gripper_max_force` 100, internal-bus gripper communication on |
| Stock yaml, read from the running controller | `interpolate_from_desired_state` false, `allow_nonzero_velocity_at_trajectory_end` false, spline interpolation, 1000 Hz update |
| Streaming yaml (`config/gen3_lite_ros2_controllers_streaming.yaml`) | both of those true; confirmed on the running controller before recording |
| `/joint_states` | about 995 Hz; velocities are real (up to 0.84 rad/s while moving). The recorder samples at 250 Hz |
| Table | 3.7 cm below the bottom face of the arm's base (± 0.3 cm). Measured as 9 1/8 in from the table to the open fingertips, which the joint angles and finger meshes put 19.5 cm above the base's bottom face |
| Object | rigid cylinder, 2 in (5.08 cm) across, 3 3/8 in (8.6 cm) tall. T1's is 6 cm by 10 cm |
| `config/sim2real/t1_sysid.json` | unchanged. No no-go boxes; the workspace was empty |

## Smoke test (`runs/smoke_real.txt`, stock yaml)

It reports `FAILED` on one check.

| Check | Real arm | Gazebo |
|---|---|---|
| Loop period | 100.1 ms, worst deviation 0.3 ms | 100.2 ms, 0.7 ms |
| Idle drift on zero actions (tolerance 1.5 mm) | 2.12 mm, straight down: **fail** | none |
| Lag on the third step of a leg | 18 to 24 mm | 18 to 21 mm |
| Error after settling (tolerance 8 mm) | 0.8 to 3.8 mm | 0.3 to 1.8 mm |
| Limits | 4 joint-capped commands; no guard block, IK rejection or stale stop | |

The drift is the settled offset described below. It appears when streaming starts and
does not grow. The tolerance was left alone.

## Arm response (G3)

| | Stock yaml | Streaming yaml |
|---|---|---|
| Held-out tool error, 95th percentile | 5.38 mm, fail | 1.63 mm, pass |
| Replays, 95th percentile | 5.3 to 6.1 mm, fail | 2.0 to 2.4 mm, pass |
| Chosen mode | desired start, linear; not identified (margins 1.05 and 1.22) | desired start, linear (margins 1.47 and 1.92) |
| Lag behind a steady ramp, per joint | 39 to 76 ms | 20 to 32 ms |
| Settled offset, measured minus commanded | joint 2 −0.2°, joint 3 +0.4°, joint 4 −0.2° | joint 2 −0.05°, joint 3 +0.1°, joint 4 −0.05° |
| Settled tool error | 3.6 to 3.9 mm, about 3 mm of it down | 1.0 to 1.1 mm |
| Settled tool error with the constant part removed | 0.5 mm | 0.2 mm |
| Tool speed in a steady run commanded at 10 cm/s | 7.0 cm/s, varying by 6.0 cm/s | 8.4 cm/s, varying by 3.7 cm/s |
| Lead-clipped commands per excitation recording | 6 to 8 | 0 |

What this says:

- **The stock yaml's failure is a constant offset, not the dynamics.** The fit has no
  offset term. With the offset removed the settled error is 0.5 mm. An offset term in the
  fit should bring the stock model inside the gate; this has not been run.
- **Most of the offset comes from the stock controller.** Starting each goal from the
  measured state never corrects it. Starting from the previous desired state cuts it to
  a quarter.
- **The stop-go motion the operator saw under the stock yaml is real** (speed varies by
  6 cm/s within a steady run). Streaming roughly halves it and does not remove it. The
  operator's impression of the streaming motion was not recorded.
- **The real arm lags less than the Gazebo-like fake arm in the handoff.** The replays
  reached the full depth (tool at z 5.3 to 5.5 cm) under both yamls, with 7 to 15 of
  about 54 commands lead-clipped under stock and 0 to 2 under streaming.

Randomization ranges from the streaming fit (`sysid_streaming.json`): delay 0 to 17.5 ms,
natural frequency 4.9 to 18 Hz, damping ratio 0.31 to 0.81.

## Gripper (G3 and the first part of G7)

| Quantity | Real | mjlab | Gazebo | Genesis |
|---|---|---|---|---|
| Closing speed, joint units/s | 1.52 (opening 1.52; 23 moves) | 0.40 | about 0.6 | about 2 |
| Delay after the command | 42 ms | | | |
| Shape of an empty close | near-constant rate, 0.13 at 0.1 s to 0.71 at 0.5 s, fully closed by about 0.7 s | constant rate | | jumps 0.24 in 0.2 s, then slows |
| Reading fully closed | 0.830 (commanded 0.85) | | | |
| Reading open | −0.072 after an open command (commanded 0.0) | | | |
| Reading closed on the object | see below | 0.45 | | 0.48 |

Closed on the 5.08 cm cylinder, three closes each:

| Recording | Placement | Readings |
|---|---|---|
| `gripper_on_cylinder_a` | off-centre | 0.599, 0.608, 0.611 |
| `gripper_on_cylinder_b` | centred | 0.570, 0.575, 0.575 |

- The close reaches about 0.53 in 0.4 s at full speed and then creeps up over the next
  1.5 s as the fingers wrap.
- Placement between the fingers changes the reading by about 0.03.
- The driver's rigid finger meshes predict about 0.55 for this diameter, so the centred
  real reading is about 0.02 above rigid geometry. The same meshes give about 0.46 for
  T1's 6 cm cylinder, which suggests a real reading near 0.48. That is an extrapolation
  from one diameter.
- The fingers gripped the top 3 cm of the cylinder: tool at z 5.2 cm, the cylinder's top
  at 4.9 cm above the base's bottom face.

## What differed from the session doc

1. **Home to reset is blocked.** The straight joint path from Kinova's home
   (`[0, -0.282, 1.315, -0.003, -1.047, 0]`) to the top-down reset pose takes the tool to
   x 0.546 m, 9.6 cm outside the guard box. The guard stopped the first run within a few
   centimetres (`recordings/sysid_stock_a_blocked.log`). The reverse path is blocked too.
   The rehearsals did not show it because the fake arm has no guard. Used instead:
   - first run: `--robot.home_position='[0.7, 0.55, 2.3, 0.0, 0.0, 0.0]'`, an intermediate
     pose with the arm folded and the wrist straight (tool at 0.25, 0.20, 0.34). Checked
     offline against the mesh guard: home to it clears the box by 4.7 cm after the first
     fifth of the path, it to reset by 10.0 cm. It ran clean on the arm;
   - every later run: `--robot.home_on_connect=false`.
2. **Descent of 14.5 cm, not 12.5 cm,** for the shorter cylinder on the lower table.
3. **The recorder ends 2 to 3 cm from the reset pose,** as the handoff predicted: 3.2 cm
   and 2.4 cm after the two stock excitation recordings. `gripper_empty_a` was recorded
   to return to the reset pose before the table was marked.
4. **The first cylinder recording was overwritten.** `gripper_on_cylinder_a.npz` is the
   second run (16:11, off-centre); the first run's data is lost.
   `gripper_on_cylinder_a.log` is that same second run's log.
5. **Extra recordings:** `sysid_streaming_a/b` and `replay_streaming_0..4`, after a driver
   restart with the streaming yaml.
6. **Not done:** step 5 (camera pose).

## To do next, none of it needing the arm

Code, each with a test:

1. A guarded route from home to the reset pose in the recorder and `policy_runner` (an
   intermediate pose in the task configuration), and a test that runs it through the
   mesh guard.
2. A per-joint constant offset in `sysid/fit.py`; refit the stock recordings.
3. `policy_runner`: check the contract before `connect()`, which moves the arm.
4. The recorder's walk-back by applied distance.
5. The session doc: steps 1 to 3 with the commands that worked.

Simulators (workstation):

1. Gripper in mjlab and Genesis: 1.52 units/s at a constant rate, about 40 ms delay,
   fully closed at 0.83, open at −0.07, and the reading on the cylinder near 0.48 with at
   least ± 0.03 of randomization.
2. Controller: desired start, linear, with the streaming ranges above.
3. Table height: 3.7 cm below the base on this bench. With the guard's floor 0.5 cm above
   the base's bottom face, no link can come within 4.2 cm of the real table.
4. Rerun G6 in Genesis, then G4 with these ranges.

Decisions for the operator:

1. Streaming yaml as the arm's standard configuration.
2. The table height: model it 3.7 cm low in simulation, or stand the object and shelf on a
   3.7 cm riser on the bench.

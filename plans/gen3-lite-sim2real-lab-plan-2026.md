# Gen3 lite sim2real lab experiment: plan

Revision 2, 8 Dec 2026. Revision 1 (same day) was written from the GitHub view of the repo. This revision is adapted to the checked-out repo (`hil_serl_ros2` at `59d2d13`), to the workstation it will be developed on, and to a measured simulator spike. What changed and why is in "Changes in revision 2"; the original critique table is kept at the end.

Read for this: the code and docs on `hil_serl_ros2` (`gen3_lite_hil.py`, `ee_delta.py`, both configs, the ROS 2 backend, the workspace guard, the Genesis backend, the HIL-SERL, handoff and Genesis docs), `kinova_restock_10hz` (model, environment, dataset), the mjlab and MuJoCo Warp docs and installed source, the Isaac Lab 3.0 install page. Not read: the SGS and OmniReset code (SGS is unreleased), anything on the robot machine.

## Bottom line

- The experiment tests the transfer pipeline, not SGS. Question: does a policy trained only in simulation, distilled to RGB, pick and place on the real Gen3 lite through the existing `gen3_lite_hil` robot class?
- Train in **mjlab** (MuJoCo Warp), on a scene built from the `kinova_restock_10hz` Gen3 lite model. Not Isaac Lab: its Newton backend runs the same MuJoCo Warp solver, nothing in this workspace uses it, and mjlab already runs on the lab workstation with the restock model (numbers below).
- The crux is the command path. The simulated policy must act through a faithful copy of `Gen3LiteHil.send_action`, including its state (reference, IK seed, resync), and through a model of the trajectory controller that is chosen by measurement, not assumed.
- Nothing goes to hardware until it passes gates in sim, including running through the real `Gen3LiteHil` class in the Genesis backend.
- Success thresholds are fixed before the run. 50 real trials for the main arm; a real-demo hedge is planned, not improvised.

## Status after the first session on the arm (10 Dec 2026)

The real-to-sim session ran on 9 Dec 2026 (`docs/GEN3_LITE_REAL2SIM_RESULTS.md`). What changed since the table below; details and commands are in `docs/GEN3_LITE_SIM2REAL.md`.

| Gate | Result |
|---|---|
| G0 | Done. `gen3_lite_hil` runs on the arm |
| G3 | Passes under the streaming controller yaml (95th percentile tool error 1.6 mm held out, 2.0 to 2.4 mm on teacher replays), fails under the stock yaml on a constant settled offset. The arm runs the streaming yaml from here on. Real gripper: 1.52 units/s at a constant rate |
| G3, training simulator | The mjlab scene's arm and gripper are fitted to the same recordings: 2.0 to 2.3 mm on the replays, gripper 1.50 units/s, reading on the cylinder 0.571 against 0.570 to 0.575 measured. The scene has the lab's 5.08 by 8.6 cm cylinder |
| G4 | Passed with randomization around the measured values. Run 6, iteration 300: 256 of 256 in the calibrated scene, 255 of 256 under the training randomization, 256 of 256 at each extreme of arm lag, gripper speed, mass and friction. Guard replay 0 of 60,900 |
| G6 | Not repeated. The Genesis scene is not calibrated to the arm; it is a second opinion now, and replays on the arm take its place for the state teacher |
| G7, G8 | Prepared: `docs/GEN3_LITE_ARM_SESSION_2.md`. Rehearsed in simulation with the teacher fed as it will be on the arm (object position from the known start and the gripper, not from the simulator): 255 of 256 with the cylinder up to 8 mm off its mark |

Found on the way:

10. **The straight joint path from Kinova's home to the task's reset pose leaves the guard box**, and the guarded move finds out halfway. Every entry point now checks its route against the guard before commanding it and goes through a folded intermediate pose when needed. The real-arm configurations no longer move the arm on connect, and the policy runner makes every check before it connects.
11. **The table is 3.7 cm below the arm's base.** The scene keeps the table level with the base; on the bench the cylinder and shelf stand on a riser. The tool box's floor and the guard's table plane leave too little finger on the cylinder otherwise.
12. **The stand-in for perception in arm R0 was the weakest part.** The teacher closes the gripper while still moving and pushes the cylinder 1.5 to 3 cm along the table; the known-start tracker assumed the cylinder stayed on its mark until the gripper stalled, and at iteration 200 the rehearsal scored 80% under randomization against 99% with the true position. The tracker now places a held cylinder where the policy carries it in simulation (recorded in the contract): 93% for that checkpoint, and 255 of 256 for the exported iteration 300. R0's result is bounded by this tracker and by how well the marks are placed, not only by dynamics.
13. **The 20-mark evaluation grid cannot be drawn** for a 5 cm cylinder on a 3 cm pitch. The arm run uses five marks (corners and middle), four episodes each, placed by the arm itself (`sim2real_gen3_lite.marks`).
14. **The arm is out of reach for a while (11 Dec 2026)**, so the simulation-only question comes first. The reset bank (four families, with the Reaching family), Success Guided Sampling written from the paper and checked against its project page's weight table, the three arms and the checkpoint comparison are built and tested; the nine runs are not started. The teacher exported for the arm solves every table, in-hand and on-shelf start of the bank but 67% of the reaching starts, so T1 measured from reaching starts has headroom and the comparison need not wait for T2. Details: `docs/GEN3_LITE_SIM2REAL.md`, section 6.

## Status after the first implementation pass (8 Dec 2026)

Branch `sim2real_gen3_lite`. How to run each piece is in `docs/GEN3_LITE_SIM2REAL.md`. All of this is hardware-free work on the workstation; nothing has touched the arm.

| Gate | Result |
|---|---|
| G1b | Passed. Scripted top-down pick and place through the command path: 256 of 256 starts succeed and hold, at 2.5 ms and at 1.25 ms physics steps (same median time, 8.1 s). Training uses 2.5 ms |
| G2, parity | Passed. Torch command path against the real `Gen3LiteHil` on fuzzed sequences of 150 to 600 steps in six scenarios: joint commands within 1e-7 rad at every step; gripper, applied action and all limit counters equal |
| G2, guard replay | Passed: the real mesh guard blocks 0 of 9,600 scripted commands and 0 of 19,200 teacher commands |
| G3 | Tools built and rehearsed on a simulated arm with a known response (mode recovered, held-out tool error under 0.2 mm; gripper speed recovered within 5%). Needs recordings from the real arm |
| G4 | Passed at the present level of randomization. Runs 1 to 3 (table starts only) never let go of the cylinder: 0%. Run 4 (half the episodes start holding it): 512 of 512 table starts, median 3.9 s. Run 5 (run 4 plus randomized gripper speed): 512 of 512, and 99.6 to 100% at five fixed gripper speeds from 0.27 to 2.9 units/s. To be repeated with G3's ranges |
| G6 | Open. The control path transfers: the exported policy file runs through the real `Gen3LiteHil` class and mesh guard in Genesis at 10 Hz with the contract matched and no guard blocks. The result depends on the checkpoint: run 4 at iteration 300 scores 43 of 50 (gate 80%; 95% interval 74 to 93%), run 4 at iteration 599 and run 5 score 0 of 50. The difference is the gripper model (findings 7 and 8) |
| G0, G5, G7 to G9 | Not started. The first session on the arm is real-to-sim only (G0, G3 and the gripper part of G7): `docs/GEN3_LITE_REAL2SIM_SESSION.md` |

Found on the way, each now handled in the code:

1. **The cylinder cannot be a primitive on the GPU.** MuJoCo Warp gives a primitive cylinder one contact point against a box or a mesh (multi-contact exists only for box and mesh pairs). Standing on the shelf it rocked by 2° at 12 to 40 mm/s indefinitely; the scripted run reached success everywhere but held it in only 83% (2.5 ms) and 63% (1.25 ms) of starts. Modelled as a 24-sided convex prism it rests (0.2 mm/s, 0.1°) and the script holds 256 of 256.
2. **Gripper joint conventions differ between the restock model and the ROS 2 URDF.** Driver: 0.0 open, 0.85 closed. Restock model: 0.96 open. The ROS 2 URDF flips the axis; the two agree on finger separation with model angle = 0.96 − driver value. Not a bug in either, but a silent sign error if missed. The distal-link coupling also differs and is unverified against the real fingers (G7).
3. **The speed limit makes command timing matter.** The cap is step ≤ speed × wall-clock time since the last command, and the defaults make that exactly one full step per period. A command sent 1 ms early is shortened by 1%; one sent after a slow first policy call and then a fast one was cut to 9%. The runner now sends commands one period apart and never closer, and warms the policy up first. Training randomizes the interval.
4. **Linear against cubic interpolation may not be identifiable** from recordings when the arm is slower than the 0.2 s segments. Where segments start (desired or measured state) is identified clearly. The fit reports both margins and takes linear on a tie.
5. **The gripper reads differently at grasp in the two simulators** (about 0.43 in mjlab, 0.48 in Genesis, on the same cylinder), because they map the driver's range onto the finger joint differently. The real reading is unknown. G7 must measure it, and training must randomize around it.
6. **Plain resets do not learn the release; the held reset families do.** Three teacher runs from table starts carried the cylinder to the shelf and held it there. By the time the policy got there its gripper output was far on the "close" side and its exploration noise had shrunk, so "open" was a 4.8-sigma sample, and no reward shaping reaches an action that is never tried. Starting half the episodes from recorded Stable Grasp and Near-Goal states fixed it in one run. This is the plan's reset-family hypothesis confirmed for T1 by necessity, though not yet as the planned three-arm comparison.
7. **A teacher exploits the simulator's gripper speed.** Trained to convergence at one speed, it starts closing a second before the fingers arrive. Three simulators, three speeds: the restock model closes at 0.40 units/s, Gazebo at about 0.6 (1.4 s to close), Genesis at about 2. The real gripper is unmeasured. The converged run-4 policy scored 0 of 50 in Genesis and 17 to 29% in mjlab with a faster gripper; the half-trained one scored 43 of 50 and 99%. Training now randomizes the speed, the G3 recording measures the real one, and a checkpoint is tested at fixed speeds before it leaves the simulator. More training is not safer: pick checkpoints by the off-nominal tests, not by training success.
8. **Speed is not the only thing the two simulated grippers disagree on.** Randomizing the speed (run 5) made the teacher robust to speed inside mjlab (99.6 to 100% from 0.27 to 2.9 units/s) and no better in Genesis (0 of 50). Not told the speed, it learned to give one early "close" and read how far the gripper moved. The restock gripper moves at a constant force-limited rate; Genesis's position-controlled one jumps and then slows. The reading when closed on the cylinder differs too (0.45 against 0.48). Widening the randomization further would be fitting one unvalidated simulator to another. The real gripper's speed, delay and response shape (G3 recording, now included) and its reading on the cylinder (G7) come first; then both models are set to it and G6 is rerun.
9. **The contract check earns its place.** On its first real use it stopped a run: the fake arm has the guard off, the policy was trained with it on.

Still to build: the Reaching reset family and the success-gated sampler (the two held families exist, sampled uniformly), randomization of contact, mass, gains and delay (ranges wait for G3), the RGB student with cameras and distillation, the computed start region (now a hand-set 12 × 8 cm, covered by the scripted check), T2.

## What is being tested

| | |
|---|---|
| Primary | Zero-shot real success of the RGB student on task T1 (cylinder to shelf), starts spread over the reachable region |
| Secondary | Where the loss comes from: dynamics, grasp contact, or vision (diagnosis ladder below) |
| Secondary | Robustness to the things a home changes: light, camera bump, clutter |
| Sim only | Whether reset families and SGS beat plain resets at lab-scale compute, on T1 and on a harder T2 |

Thresholds for the primary result, 50 trials, nominal conditions:

| Real successes | 95% interval | Reading | Next |
|---|---|---|---|
| 35 or more (70%) | 56–81% at 35 | Pipeline viable | T2 on hardware; carry the recipe to the home plan |
| 15–34 | | Partly works | Diagnosis ladder, then the real-demo arm |
| under 15 (30%) | 19–44% at 15 | Not working here | Stop; fix in ladder order before more trials |

## What exists, checked against the code

In `lerobot-ros` (`hil_serl_ros2`):

- `--robot.type=gen3_lite_hil`: actions `delta_x/y/z` in [-1, 1], 1 cm per unit, 10 Hz, optional gripper (0 close, 1 stay, 2 open). Tool orientation frozen. Observation: six joints, gripper, tool xyz (10 numbers) plus one image per camera.
- Limits on every command: step and speed caps (0.1 m/s), 3 cm lead limit, tool box, three IK rejection rules (4 mm, 0.03 rad, 0.2 rad joint jump), whole-step joint scaling to 0.1 rad from the measured pose, mesh-based workspace guard, no-go boxes, watchdog, stale-observation stop.
- `ee_delta.py` has no ROS imports; the limiter and the pinocchio kinematics run without hardware.
- Backends for the same robot class: a fake arm (instant tracking), Genesis (cylinder and shelf, privileged `task_state()`, CPU, real time, one environment), ROS 2.
- A Gazebo container with the stock kortex controllers (no graspable object).
- A HIL-SERL result in Genesis: 8/10 at 35k steps, 7/12 on review, object start ±1 cm, failures all from off-centre first grasps; 10,265 box-clipped commands; 152 IK rejections in a near-singular wrist region inside the 16 × 24 cm task box.
- 100 hardware-free tests. On the workstation: 98 pass, 2 skip (they need the kortex meshes).

Three things the code shows that revision 1 got wrong or left out:

1. **The command path is stateful.** The delta is added to the previous *target*, not the measured tool. When the joint cap shortens a command the reference still advances along the intended line. IK is seeded from the previous IK solution. The reference resyncs to the measured pose after a 0.5 s gap, and restarts from the last accepted target after a guard block. The speed cap uses wall-clock time since the last command. A port that copies `limit_step` stage by stage and ignores this state trains on a different controller.
2. **How the trajectory controller interpolates is not settled.** Each command is a one-point `FollowJointTrajectory` goal, positions only, due 0.2 s out, preempting the last. `interpolate_from_desired_state: true` exists only in the opt-in `config/gen3_lite_ros2_controllers_streaming.yaml`. The HIL-SERL docs and the Gazebo container use the stock kortex yaml, where (per that file's comment) each goal starts from the measured state at rest. The Genesis backend does a third thing: it eases linearly from the previous goal. These give different lag and different stop-go behaviour at 10 Hz.
3. **The reachable region is small.** With the top-down orientation frozen, the task box used in Genesis is x 0.24–0.40, y 0.04–0.28, z 0.05–0.24 m with the shelf inside it. "Starts anywhere on the table" is not available; the start region has to be computed from IK reachability inside the tool box.

Status per the docs (18 Nov 2026): the joint-trajectory, twist and gripper paths are verified on the physical arm; the `gen3_lite_hil` class had not run on it. The 2 cm lag at 0.1 m/s is a Gazebo figure. Nothing in this checkout (no commits after 18 Nov, no `runs/` or `data/`) shows that the real-arm session has happened since.

In `kinova_restock_10hz` (not in this repo, same arm):

- A MuJoCo Gen3 lite scene from stock meshes with finger torque (3.5 N·m), pad contact (`condim` 4, elliptic cone, `impratio` 10, μ 1.5) and shelf friction fitted to real demo outcomes; 52 real demos that replay to the full task 52/52 on MuJoCo 3.3.7.
- The fit is to demo outcomes from the older study (velocity commands, ROS 1 bags). It says nothing about how the arm tracks commands through `joint_trajectory_controller`.

## Machines

| | Workstation (this plan's development box) | Robot machine |
|---|---|---|
| OS | Pop!_OS 22.04, kernel 6.16 | Ubuntu 24.04 with ROS 2 Jazzy (or the 26.04 Lyrical box) |
| GPU | RTX 3080 Ti, 12 GB, driver 580.82 | to be recorded at G0 |
| ROS 2, Docker | neither installed; no sudo for the agent | Jazzy, kortex workspace, optional Gazebo container |
| Runs | control-path port and all hardware-free tests, mjlab training, Genesis sim-to-sim, analysis | anything that needs `rclpy`: the real controllers in Gazebo, system-identification recordings, calibration, every real-arm trial |

The repo's ROS-dependent packages install on the workstation with `pip install --no-deps -e . -e lerobot_robot_ros -e lerobot_teleoperator_devices` (their ROS message dependencies are not on PyPI). Environments: `lerobot-ros-06` (Python 3.12, lerobot 0.6.1, torch 2.11) for the repo; `mjlab-spike` (Python 3.12, mjlab 1.6.1, MuJoCo 3.11) for training. The Tufts cluster (L40S, A100) is the overflow for long teacher or student runs.

## Hardware facts that shape the design

- Gen3 lite: 6 DoF, 500 g payload, 760 mm reach. Low-level modes are position, velocity and current; the datasheet lists no torque mode. Treat joint torque sensing as absent until checked on the unit.
- No collision detection is assumed. Software limits and the emergency stop are the protection.
- Built-in two-finger gripper, underactuated, with mimic joints. In the repo's sims it took 1.4 s to close (Gazebo) and stalled near 0.48 on a 6 cm cylinder (Genesis). The repo's docs sometimes call it a "Robotiq 2F-85"; it is the Gen3 lite's own gripper.
- No built-in wrist camera. Anything at the wrist shares the 500 g payload with the object and must be added to the collision meshes.
- The driver has reported zero joint velocities (`observe_joint_velocities` is off for that reason).

## Design

### 1. Simulator: mjlab on MuJoCo Warp

Measured on the workstation, 8 Dec, restock scene unless noted:

| Test | Result |
|---|---|
| mjlab's built-in pixel task (arm lifts a cube from RGB), 1,024 envs | trains; 0.58 s per PPO iteration (24 steps), about 42,000 env steps/s |
| Physics, 4,096 worlds, 80 × 1.25 ms substeps per 10 Hz step | 14,500 control steps/s; 2.7 GB VRAM |
| Physics, 1,024 worlds, same | 5,600 control steps/s; 1.0 GB VRAM |
| Batch render, top + wrist, 64×64, 1,024 worlds | 22 ms per batch; under 1 GB VRAM |
| Batch render, top + wrist, 128×128, 1,024 worlds | 79 ms per batch |
| CPU MuJoCo renderer, 128×128 | 205 images/s on one thread |

Known problems, each with its handling:

| Problem | Handling |
|---|---|
| The restock calibration does not carry across MuJoCo versions: 52/52 demos replay on 3.3.7, 32/52 on 3.11 CPU (mjlab pins 3.11), same harness. On the GPU 48/52 end with the can upright beside the goal can (a looser check than the stage tracker); final positions differ from CPU by a median 1.7 cm | Treat the restock contact values as a starting point. Re-validate grasp and placement on 3.11/Warp (gate G1b) before training on them; widen randomization around them |
| MuJoCo Warp gives cylinder–box, cylinder–mesh and cylinder–cylinder pairs at most one contact point | Check that a standing cylinder is stable on the shelf and in the fingers under perturbation (G1b); if not, model the object as a mesh or capsule-capped cylinder |
| mjlab ignores `<option>` in entity XML and rejects an entity with more than one free body | Split the scene into robot, object and shelf entities; solver options go in the mjlab config |
| No pick-and-place task or teacher-student example in mjlab; per-world camera pose randomization is not documented | We write the task, the distillation config (RSL-RL has the algorithm) and a camera-pose event term |
| The batch renderer is a single-hit ray caster, not photorealistic | Appearance randomization, calibration check, and the real-demo arm R2 |
| 80 substeps per control step is the main cost | Test 2.5 ms × 40 against 1.25 ms × 80 on grasp outcomes in G1b; use the coarser step if they agree |

Fallbacks if mjlab fails a gate: ManiSkill3 (the repo has a backend), then Isaac Lab 3.0 with Newton (installs on 22.04; same solver, heavier stack).

Genesis stays as the sim-to-sim checkpoint, not the training sim.

### 2. Tasks

- **T1, cylinder to shelf.** The repo's Genesis task, so there is a baseline: cylinder r 3 cm, h 10 cm, 85 g; shelf 12 × 10 × 8 cm. Built in MJCF with the restock arm, gripper and contact parameters. Top-down grasp, orientation frozen, three translation axes plus gripper. Success ignores yaw. Start region: every table position the tool can reach top-down inside the tool box with no IK rejection on the approach, computed with the control model and written into the contract; expected to be roughly 12 × 12 cm, against ±1 cm in the Genesis run. Shelf pose varied by a few millimetres.
- **T2, cylinder into a socket** with a few millimetres of clearance. Same action space. Sim only until T1 passes on hardware. On hardware it needs a chamfered or lined socket and a tool-box floor at seated height, because a position-controlled arm with no force sensing will push on a jam.

### 3. Action and control-path model

The sim policy outputs exactly the `gen3_lite_hil` action. `sim2real_gen3_lite.control_model` is a batched torch copy of `Gen3LiteHil.send_action`, with the same state per environment:

1. Resync: on the first command, or after a gap over 0.5 s, the reference is the measured tool position and joints, and the held orientation is the frozen one (or the measured one if more than 0.15 rad away).
2. `limit_step`: action clip, step cap, speed cap (from the time since the last command), lead limit against the measured tool, tool box (widened to the reference where the arm starts outside).
3. Damped-least-squares IK from the reference joints (30 iterations, damping 0.03, rotation weight 0.3, 0.05 rad per iteration, joint limits), then the three rejection rules. A rejected step holds.
4. Whole-step joint scaling to 0.999 × 0.1 rad from the measured joints.
5. Guard: table plane for the tool and fingertips, guard box, no-go boxes (a simplified stand-in for the mesh guard). A blocked command holds the last accepted target and the reference restarts there.
6. Reference update: on a capped step the reference still advances to the intended target.
7. Gripper: discrete command latched to an open or closed target.

Below that, two more models, both parameterized:

8. Trajectory controller: a one-point goal due `action_time` out. Start state `desired` (previous desired state, the streaming yaml and the Genesis backend) or `measured` (stock yaml). Interpolation linear or cubic.
9. Actuator: per-joint delay and a second-order response, or the simulator's position drives with identified gains.

Parity is tested on whole command sequences against the real `Gen3LiteHil` on the fake backend (with lag injected so every limit binds), not only stage by stage. The mesh guard is not batched, so a sample of sim rollouts is replayed through the real guard offline and the blocked fraction reported.

Leaning on limits must not pay: a small penalty on clipped, rejected and blocked commands, and the applied action (not the requested one) is what the student imitates.

### 4. System identification

Operator-run recordings on the real arm, all through the existing class, with `--run.confirm_motion=true`:

- The smoke test's 3 cm legs on each axis, a slow Cartesian sweep, a diagonal move, and a chirp in step length. Logged at the control rate: action, applied action, reference, commanded joints, measured joints, limit flags, timestamps.
- The controller yaml in use, the `joint_trajectory_controller` version, `/joint_states` rate, whether velocities are real.
- Gripper close and open: finger position against time, empty and on the cylinder.
- Camera latency (an LED or a motion onset seen in both joint state and image).

Fit: the trajectory-controller mode (four combinations) and per-joint delay, natural frequency and damping, by simulating the logged command sequence through models 8 and 9 and minimizing tool-path error. Validate on a recording not used for the fit. Randomize around the fitted values. Until recordings exist, the same fit runs against the Genesis backend and the Gazebo container as rehearsals.

### 5. Teacher

- PPO (RSL-RL) on privileged state: the 10-number state, previous applied action, object pose relative to the tool, shelf pose. Noise on all of it.
- Reward: binary success, plus the limit-leaning penalty, plus the minimum shaping needed to learn at all (decided by the random-policy probe below).
- Three arms, compared in sim at equal compute, three seeds each: reset pose only; reset families sampled uniformly; reset families with SGS.
- Reset families for T1: Reaching (arm anywhere in the tool box, object anywhere in the start region), Stable Grasp (object in hand), Near-Goal (object held over the shelf, or resting on it with the gripper closed). The bank is generated by running the emulated control path, letting each state settle and keeping only valid ones.
- SGS: no released code; implement from the paper's equations and check the weight curve against the project page's table. Pool of 1,024–2,048 at 4,096 environments; log the median visit count.
- Before any long run, probe each reset family with a random policy. If the easiest family never succeeds, nothing will learn.

Only the best teacher is distilled.

### 6. Student

- Inputs: the 10-number state, previous applied action, and images with a short history (two to five frames).
- A small CNN or ResNet-18 per camera; RSL-RL distillation in sim: the student acts, the frozen teacher labels.
- Cameras are chosen in sim, then built. Candidates: the head-on view the HIL-SERL configs assume, an elevated side view, a wrist view. Train a student per layout and compare success under camera jitter. The head-on view at 128×128 from 0.7 m leaves the 6 cm cylinder 7 to 13 pixels wide with depth along the optical axis, so crop to the workspace before resizing.
- If a wrist camera is chosen: camera, mount and cable under 150 g; add the mount to the URDF, the guard and the sim.
- Visual randomization: lighting, backgrounds, table and object colours, robot appearance, camera pose and intrinsics, exposure, white balance, gamma, blur, noise. Build the scene to match the lab first, then randomize around it.
- Physics randomization around the identified values: object mass and friction, pad friction, gripper timing, encoder bias, table height, action and image latency.
- Lab side: matte mat, even light, reflective surfaces taped, fixed exposure, white balance and focus.

### 7. Camera calibration

- Fixed camera: a ChArUco board on the table, registered to the base frame by touching the tool tip to known board points; solve for the camera pose; write it to the contract.
- Check: overlay a sim render on the live frame with the arm at three known poses. Record the residual.
- Set the sim's camera jitter to at least three times the measured calibration repeatability, and no less than ±3 mm and ±3°.

### 8. Contract and deployment

- One `contract.json`, written by the training side and checked at load by the robot side against the live robot config: observation keys, order and units; action meaning; every limit the control model copied; the controller mode it was trained with; image size, crop, colour order and scaling; camera intrinsics and extrinsics; normalization constants; the start region; a hash. The repo already lost time to a uint8-versus-float image mismatch.
- The exported policy is a single TorchScript file with normalization inside. Only that file and the contract cross between the mjlab environment and `lerobot-ros-06`.
- `sim2real_gen3_lite.policy_runner` drives `Gen3LiteHil` (fake, Genesis, real) at 10 Hz with CSV logging in the style of `hilserl_gen3_lite.run_logging`. It refuses to start on a real arm without `--run.confirm_motion=true`, and refuses on any contract mismatch.
- All existing limits stay at their defaults. The operator rule stays: only the operator runs commands that move the arm.

### 9. Evaluation

- Fixed grid of object starts inside the start region, written down before the run. Operator success key, as now.
- Real arms:
  - **R0, state teacher from a known start.** The object is placed on a measured mark; the teacher gets that pose until the gripper stalls on the object, then assumes it is in hand. 20 trials. Isolates dynamics and grasp from vision.
  - **R1, RGB student, zero-shot.** 50 trials nominal. Then 20 each with changed lighting, a measured camera bump, and distractor objects.
  - **R2, student plus a small real-demo set**, only if R1 lands in the middle band.
  - HIL-SERL on the real arm is a useful comparison if that session has happened; it is not required.
- Report four numbers side by side for every policy: sim teacher, sim student, Genesis sim-to-sim, real.
- Test more than one checkpoint.

## Gates

| Gate | Check | Pass (proposed) | Where | If it fails |
|---|---|---|---|---|
| G0 | Real-arm smoke test passed; controller yaml, `/joint_states` rate and velocities known; robot-machine GPU, RAM, OS recorded | all known | robot machine | finish bring-up first |
| G1 | Simulator spike: physics and batch rendering on the workstation GPU | done, table in section 1 | workstation | — |
| G1b | T1 scene in mjlab on MuJoCo 3.11/Warp: a scripted top-down grasp lifts and places the cylinder; standing cylinder stable; 2.5 ms against 1.25 ms steps | 95% scripted success over the start region; outcomes agree across step sizes | workstation | contact parameters, object geometry, step size |
| G2 | Torch control path against `Gen3LiteHil` on whole sequences; sim rollouts replayed through the real guard | joint commands within 1e-6 rad on fuzzed sequences; under 1% blocked | workstation (guard replay needs the kortex meshes) | fix the model, not the policy |
| G3 | System identification on held-out recordings | tool-path error under 5 mm at 0.1 m/s | recordings on the robot machine; fit anywhere | more recordings; richer actuator model |
| G4 | Teacher on T1, full start region, full randomization | 90% held-out | workstation | reward, resets, action scale |
| G5 | Student against teacher in sim, with camera jitter at the measured tolerance | within 5 points | workstation | camera layout, history, teacher inputs |
| G6 | State teacher through the real `Gen3LiteHil` class in Genesis | 80% | workstation | control-path or physics mismatch |
| G7 | On the arm: replay five sim action sequences; 20 scripted grasps on a grid | paths within lag tolerance; grasp rate near sim | robot machine | actuator or gripper model |
| G8 | R0 on the arm, 20 trials | 14 of 20 | robot machine | dynamics or contact gap; back to G3 and G7 |
| G9 | R1 on the arm, 50 trials | thresholds above | robot machine | diagnosis ladder |

The RGB student is also run in Genesis. Its renderer differs from MuJoCo Warp's, so that is a free test of visual robustness, but a failure there is ambiguous and does not gate.

Diagnosis ladder when R1 underperforms: R0 result, then paired frames (re-render the real joint trajectory in sim and compare the student's actions on real and rendered images), then the perturbation conditions, then R2.

## Branch layout

Branch `sim2real_gen3_lite` from `hil_serl_ros2`. Packages sit at the repo root like `hilserl_gen3_lite`, and are added to the root `pyproject.toml`:

```
sim2real_gen3_lite/
  contract.py              # schema, hash, checks against a live robot config
  control_model/
    kinematics.py          # batched torch FK, Jacobian, DLS IK from the URDF
    limits.py              # batched limit_step
    command_path.py        # stateful copy of Gen3LiteHil.send_action
    trajectory.py          # trajectory-controller and actuator models
  sysid/                   # operator-run recorder, fit, held-out report
  calib/                   # ChArUco pose, touch registration, overlay check
  policy_runner.py         # exported policy + contract -> Gen3LiteHil
config/sim2real/           # task, limits, camera, evaluation grid
docs/GEN3_LITE_SIM2REAL.md
tests/test_sim2real_*.py   # sequence parity against Gen3LiteHil; contract; runner; fit
  guard_replay.py          # simulated commands through the real mesh guard
  t1_task.py               # T1's numbers, shared by both sides
mjlab_gen3_lite/           # separate environment (mjlab): T1 scene from the restock
                           # model, control path as the action term, scripted and
                           # resting checks, teacher config, export, evaluation.
                           # To come: reset bank, SGS sampler, student, T2
```

`mjlab_gen3_lite` imports `sim2real_gen3_lite.control_model`, so there is one copy of the command path. `control_model` depends only on torch and numpy.

## Order of work

1. Contract, control-path port, sequence parity tests, policy runner (workstation, no hardware). G2.
2. T1 scene in mjlab and the scripted-grasp check. G1b.
3. System-identification recorder and fit, rehearsed on a simulated arm with a known response (done); then recordings on the arm (operator). G0, G3.
4. Teacher ablations on T1, then T2. G4.
5. Camera layout study, student. G5.
6. Genesis sim-to-sim. G6.
7. Hardware: G7, then R0, then R1 and its perturbations.

No dates are given. The real arm's lag and controller mode are the unknowns that set the pace.

## Main risks

| Risk | Why | Mitigation |
|---|---|---|
| Control-path mismatch | Limits bind often (the joint cap on about a third of commands in Gazebo); the controller's interpolation mode is unverified | G2, G3, G6, G7 before any policy trial |
| Gripper contact | Underactuated fingers; restock contact values do not carry across MuJoCo versions; one-point cylinder contacts on the GPU | G1b; G7 grasp grid; high-friction tape on the cylinder; fit aperture and timing |
| Small reachable region | Top-down orientation, near-singular wrist region inside the box | Start region computed and written to the contract; IK-rejection penalty |
| Vision gap | Ray-cast renderer; OmniReset's own zero-shot RGB insertion was 25% | camera chosen in sim; calibration check; R2 hedge |
| Policy leans on limits | Seen in Genesis; arm has no collision sensing | penalty in sim; operator protocol; default limits untouched |

## Decisions needed from you

1. Which controller yaml does the real arm run under `gen3_lite_hil`: stock, or the streaming variant? If undecided, G3 decides by which mode fits and which moves better.
2. Wrist camera: are you willing to print and fit a mount if the sim study favours it?
3. Has the real-arm smoke test or the HIL-SERL session run since 18 Nov?
4. T2: is a socket insertion the right harder task, or is there a lab task you care about more?
5. Is the Tufts cluster available for the long teacher and student runs, or is everything to fit on the 3080 Ti?

## Changes in revision 2

| # | Revision 1 said | Found | Change |
|---|---|---|---|
| 1 | Isaac Lab 3.0 with Newton | Same solver as MuJoCo Warp; nothing here uses it; mjlab runs the restock model on the workstation at usable speed | Simulator is mjlab; G1 recorded as measured; G1b added |
| 2 | Did not mention `kinova_restock_10hz` | A contact-fitted Gen3 lite MuJoCo model and 52 real demos exist; the fit is version-sensitive (52/52 on 3.3.7, 32/52 on 3.11) | Scene built from it; re-validation is a gate, not an assumption |
| 3 | Controller interpolates from the previous desired state | True only with the opt-in streaming yaml; the stock yaml and the Genesis backend each differ | Controller mode is a model parameter chosen in G3; G0 records the yaml; decision 1 |
| 4 | Six-stage stateless control path | `send_action` keeps a reference, an IK seed, a resync rule and a guard-block rule | Section 3 rewritten; parity tested on sequences |
| 5 | Object "anywhere in the reachable table region" | The task box is 16 × 24 cm with the shelf inside and a near-singular wrist region | Start region computed from the control model |
| 6 | Compute: RTX 3080, 10 GB | Workstation has a 3080 Ti (12 GB); the cluster exists | Machines table; compute risk dropped |
| 7 | One machine assumed | Workstation has no ROS 2 or Docker | Each gate says where it runs |
| 8 | `sim2real_gen3_lite/` subfolders, training code "apart" | Repo keeps packages at the root with a shared `pyproject.toml` | Layout section |

## Adversarial critique of v1 and what changed

v1 in brief: fork UWLab and port OmniReset to the Gen3 lite in Isaac Lab; SGS over a 32,768 pool; privileged teacher; wrist plus head-on student at 128x128; export and run through `Gen3LiteHil`; 50 real trials; three weeks.

| # | Attack | Verdict | Change |
|---|---|---|---|
| A | Seven new things at once; a poor real result explains nothing | Upheld | Plain teacher-student is the baseline; resets and SGS are sim ablations; three real arms at most |
| B | T1 cannot test SGS; easy tasks tie with uniform sampling | Upheld | The experiment tests transfer; T2 added for the SGS question, in sim |
| C | Control path hand-waved; real lag unmeasured | Upheld, most serious | Section 3, gates G2, G3, G6, G7 |
| D | Forking UWLab is the expensive route; torque-level controller does not fit this arm | Upheld | Own small task; UWLab only if needed later |
| E | Gripper contact is an unmodelled gap | Upheld | Grasp grid on hardware; gripper timing and aperture in system identification |
| F | 32,768 pool starves at 4,096 environments | Upheld | Pool of 1,024–2,048; log visits |
| G | Compute assumed, not measured | Upheld | Measured (revision 2) |
| H | Simulator asserted without criteria | Upheld in revision 2 | mjlab, on measurements |
| I | Head-on view is coarse; wrist camera has payload and guard costs; no calibration procedure | Upheld | Camera layout chosen in sim; mass budget; section 7 |
| J | No way to separate vision from dynamics | Upheld | R0 arm and the ladder |
| K | Small samples are noise | Upheld | 50 trials, intervals, fixed grid |
| L | Two environments, no checked interface | Upheld | Contract file with hash |
| M | Policy may lean on limits on an arm with no collision sensing | Upheld | Penalty in sim; limits and operator rule unchanged |
| N | Plan assumes real-arm bring-up is done | Upheld | G0 |
| O | Privileged teacher may be unimitable from pixels | Partly | G5 gap check; point-cloud teacher only if the gap appears |
| P | A lab pass says little about home | Upheld | Perturbation conditions in R1 |
| Q | Timeline is a guess | Upheld | Dates removed; gates instead |
| R | Zero-shot prior is weak; thresholds must precede the run | Upheld | Thresholds table; R2 planned |
| S | Sim may send commands the real guard blocks | Upheld | Offline replay through the mesh guard in G2 |
| T | SGS reimplementation unverified | Upheld | Check against the project-page weight table |

## Sources

- lerobot-ros, branch `hil_serl_ros2`: https://github.com/dirkmcpherson/lerobot-ros
- gen3-lite-ros2: https://github.com/AABL-Lab/gen3-lite-ros2
- Kinova Gen3 lite datasheet (via Clearpath): https://docs.clearpathrobotics.com/assets/files/clearpath_robotics_022586-TDS1-d2396f9ed7dab56f668237162a3e5f4d.pdf
- ros2_kortex: https://github.com/Kinovarobotics/ros2_kortex
- mjlab: https://github.com/mujocolab/mjlab , docs https://mujocolab.github.io/mjlab/ , paper https://arxiv.org/abs/2601.22074
- MuJoCo Warp: https://mujoco.readthedocs.io/en/latest/mjwarp/ , https://github.com/google-deepmind/mujoco_warp
- Isaac Lab 3.0 installation: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html
- Isaac Lab tutorial repo (teacher-student recipe): https://github.com/isaac-sim/IsaacLabTutorial
- UWLab (OmniReset code): https://github.com/UW-Lab/UWLab ; Thunder fork: https://github.com/morning-star-7/UWLab
- SGS project page: https://sgs-rl.github.io/ and paper: https://arxiv.org/abs/2610.12465
- OmniReset: https://arxiv.org/abs/2603.15789
- SGS replication (Advanced Metal Research): https://advanced-metal-research.github.io/robot-policy-testing/sgs-rl/
- Squint: https://arxiv.org/abs/2602.21203
- lerobot-sim2real: https://github.com/StoneT2000/lerobot-sim2real
- Checkpoint advice for low-cost-arm sim-to-real: https://www.ay-robots.com/blog/en/sim-to-real-for-a-low-cost-arm
- Local: `~/workspace/kinova_restock_10hz` (model, dataset, roadmap); spike scripts and outputs from 8 Dec (kept with the branch under `mjlab_gen3_lite/spike/`)
- Project notes cited by revision 1 and not found on the workstation: `sgs-sim2real-notes-2026.md`, `home-sim2real-plan-2026.md`

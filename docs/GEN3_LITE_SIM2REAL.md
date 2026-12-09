# Gen3 Lite sim-to-real: what is built and how to run it

The plan is `plans/gen3-lite-sim2real-lab-plan-2026.md`. This page is the working
reference for the code on branch `sim2real_gen3_lite`: what each piece does, the command
for each step, which machine it runs on, and which gates have a measured result.

**Safety.** The operator runs every command that moves the arm, with a hand on the
emergency stop. The three entry points that can move it (`policy_runner`, `sysid.record`,
and the existing HIL-SERL ones) refuse to start on a real arm without
`--run.confirm_motion=true`. Nothing here changes the default limits in
`Gen3LiteHilConfig`.

## The two sides

| | Robot side | Training side |
| --- | --- | --- |
| Package | `sim2real_gen3_lite/` | `mjlab_gen3_lite/` |
| Environment | the repo's lerobot environment (`lerobot-ros-06` on the workstation, `gen3_lite_env.sh` on the robot machine) | `mjlab-spike` (mjlab 1.6.1, MuJoCo Warp 3.11) |
| Imports | lerobot, this repo's robot classes | mjlab, and from the robot side only `control_model`, `contract`, `t1_task` (torch only) |
| Needs ROS | only to talk to a real arm or Gazebo | never |

What crosses between them is one directory per exported policy: `policy.pt` (TorchScript)
and `contract.json`.

## Machines

| Step | Workstation (Pop!_OS 22.04, RTX 3080 Ti, no ROS) | Robot machine (Ubuntu 24.04, ROS 2 Jazzy) |
| --- | --- | --- |
| Tests (`pytest tests`) | yes | yes |
| mjlab training, scripted checks, export | yes | no GPU needed there |
| `policy_runner` on the fake arm | yes | yes |
| `policy_runner` in Genesis | yes: `lerobot-ros-genesis` (a clone of `lerobot-ros-06` plus genesis-world 1.4.7), passing `--robot.urdf_path=tests/fixtures/gen3_lite.urdf --robot.mesh_package_dirs='["<ros2_kortex checkout>"]'` because there is no ROS to find them | yes |
| `guard_replay` | yes, with a ros2_kortex checkout for the meshes | yes |
| `sysid.fit`, `calib.camera_pose` | yes | yes |
| `sysid.record`, anything against Gazebo or the real arm | no | yes, operator |

On the workstation: `source ~/anaconda3/etc/profile.d/conda.sh && conda activate lerobot-ros-06`
(or `mjlab-spike`). The Kinova meshes are in a ros2_kortex checkout; point the tests at
it with `KORTEX_DESCRIPTION_PARENT=~/workspace/ros2_kortex_ws/src/ros2_kortex`.

## 1. The command path, shared by both sides (`sim2real_gen3_lite/control_model`)

A batched torch port of what `Gen3LiteHil.send_action` does to an action before the arm
sees it. The simulator runs this in front of its physics, so a policy trains against
the limits it will meet.

| File | What it copies |
| --- | --- |
| `kinematics.py` | pinocchio FK, Jacobian and the damped-least-squares IK of `ee_delta.ArmKinematics`, with the same early exit per environment |
| `limits.py` | `ee_delta.limit_step`: action clip, step cap, speed cap on wall-clock time, lead limit, tool box |
| `command_path.py` | the stateful part: resync after 0.5 s, reference tracking, IK seeded from the last solution, IK rejection, the per-joint cap (and the reference following the capped step), guard block and hold, gripper latch and toggle |
| `trajectory.py` | what happens after the command is sent: the trajectory controller (segment starts from the previous desired or the measured state; linear or cubic) and a delay plus second-order response per joint. `ArmSim` chains all of it into a contact-free arm |

The guard in simulation is a proxy (the tool frame against the table plane and guard
box, plus optional spheres). It does not see the elbow or self-collision; `guard_replay`
measures what that misses.

**Gate G2, measured.** `tests/test_sim2real_control_model.py` drives the real
`Gen3LiteHil` (on a fake arm that lags) and the torch model with the same fuzzed action
sequences, 150 to 600 steps each, across six scenarios: home orientation, top-down in the
task box, IK rejections, an arm that starts away from the frozen orientation, a fast
arm, and guard blocks. Joint commands agree to 1e-7 rad at every step, as do the
gripper command, the applied action and every limit counter. In single precision on the
GPU the model stays within 0.002 mm of double precision over 150 steps.

## 2. The contract (`sim2real_gen3_lite/contract.py`)

`contract.json` records what the policy was trained under: observation layout, camera
size and preprocessing, action meaning, every number the command path reads, a
signature of the kinematic chain, what stood in for the arm in simulation, the start
region and evaluation grid, and the policy file's hash. `require_match` compares it
with the live robot configuration and lists every difference; `policy_runner` will not
start if there is one. A difference can be accepted by name
(`--runner.accept_mismatch`), which is printed and logged; the only intended use is the
fake arm, which has no guard.

The check also covers how the goal is sent: the trajectory goal time
(`action_time_from_start_sec`, 0.2 s) must equal the simulated one, and
`stream_velocities` must be off, because the controller model is for positions-only
goals.

Both sides call `preprocess_image` for camera frames, and it refuses anything but uint8
frames of the size in the contract.

## 3. Running a policy (`sim2real_gen3_lite/policy_runner.py`)

```bash
# plumbing check on the fake arm (no hardware, no ROS)
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_fake.json \
    --policy_dir=exports/teacher_t1 --run.dir=runs/fake_check

# the state teacher on the real arm (arm R0). The operator runs this.
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_real_teacher.json \
    --policy_dir=exports/teacher_t1 --run.dir=runs/r0_teacher --run.confirm_motion=true
```

It goes to the reset pose with the guarded joint move, then runs observe, policy,
`send_action` at the control rate. Commands are sent one control period apart and never
closer: the robot's speed limit is on wall-clock time, so a command sent early is
shortened. The policy is warmed up before the first command for the same reason.
`steps.csv` has one row per command (observation, action, applied action, send interval,
observation-to-command latency, limit counters); `episodes.csv` one per episode.

For a state teacher on the real arm there is no camera, so the object position comes
from `KnownStartObject`: the object starts on a measured grid mark and is taken to move
with the tool once the gripper, asked to close, stalls partway. The operator places the
object on the mark the runner names and scores each episode.

## 4. System identification (`sim2real_gen3_lite/sysid`)

```bash
# on the robot machine, operator; about 40 s of small moves within 5 cm of the reset pose,
# then the EMPTY gripper closes and opens twice (--gripper_cycles=0 to skip)
python -m sim2real_gen3_lite.sysid.record --robot.type=gen3_lite_hil --robot.use_gripper=true \
    --robot.reset_joint_positions='[0.323,-0.356,1.508,1.571,1.278,-0.201]' \
    --out=recordings/sysid_stock_a.npz --note="stock controller yaml" --run.confirm_motion=true

# anywhere
python -m sim2real_gen3_lite.sysid.fit recordings/sysid_stock_a.npz recordings/sysid_stock_b.npz \
    --urdf tests/fixtures/gen3_lite.urdf --out config/sim2real/sysid_stock.json
```

The session on the arm, step by step with every command and what to bring back, is in
`docs/GEN3_LITE_REAL2SIM_SESSION.md`. Besides the excitation recording above, the
recorder makes two more kinds: the gripper closed on the cylinder (`--arm_plan=false
--descend_cm=12.5`; the fit's `--gripper`) and replays of simulated teacher motions in
an empty workspace (`--plan_file=config/sim2real/replay/t1_teacher_0.npz`; the fit's
`--validate`), which test the fitted model on policy-like motion it was not fitted to.
`config/sim2real/t1_sysid.json` carries the robot settings for all of them.

The fit replays the recorded joint commands through the four controller modes and fits
a delay, natural frequency and damping ratio per joint. It reports which mode fits, by
what margin, the tool-position error on the held-out part of each recording (the gate:
95th percentile under 5 mm), and randomization ranges for training. From the gripper
cycle it reports the gripper's closing and opening speed and its delay; gate G6 showed
that a teacher depends on that speed (below).

**Rehearsed, not yet run on the arm.** `tests/test_sim2real_sysid.py` records through
the real `Gen3LiteHil` on a fake arm with a known response and fits it. Where segments
start (desired or measured state) is recovered with a 10 to 16 times error margin and
the held-out tool error is under 0.2 mm. The same dry run from the command line, at the
real 10 Hz (`--rehearse=measured,linear,0.03,5,0.8`, see the recorder's docstring),
returned measured start, linear, 30 ms, 4.8 to 5.0 Hz, damping 0.81 to 0.84, with a
held-out error of 0.11 mm. Two things the rehearsal showed:

- Linear against cubic interpolation is not always identifiable (an arm slower than the
  0.2 s segments smooths both into nearly the same motion). The fit then takes linear and
  says so.
- Delay, bandwidth and damping trade off against each other. Their sum, the lag behind
  a steady ramp, is what the recordings pin down, and the fit reports it.

## 5. Camera pose (`sim2real_gen3_lite/calib`)

`camera_pose.py` gives a fixed camera's pose in the base frame from one image of a
ChArUco board and four or more tool-tip touches on board corners, with three residuals
(reprojection, touch fit, leave-one-out). The steps are in the module's docstring. It is
tested on rendered boards with simulated touches; it has not seen a real camera.

## 6. Task T1 in mjlab (`mjlab_gen3_lite`)

The arm, gripper, finger contact values and gains come from the calibrated restock
model in `kinova_restock_10hz` (set `KINOVA_RESTOCK_ASSETS` if it is not at
`~/workspace/kinova_restock_10hz/kinova_restock/assets`). The scene is built in code:
base at the world origin, table top at z = 0, the T1 cylinder and shelf from
`sim2real_gen3_lite/t1_task.py`. The policy's action goes through `EeDeltaAction`, which
runs the command path once per control period and the trajectory controller on every
physics step.

```bash
conda activate mjlab-spike
python -m mjlab_gen3_lite.check_scripted_grasp --num-envs 256            # gate G1b, grasp
python -m mjlab_gen3_lite.check_rest                                      # gate G1b, resting stability
python -m mjlab_gen3_lite.reset_states                                    # re-record the held start states after a scene change
WANDB_MODE=disabled python -m mjlab_gen3_lite.train Gen3Lite-T1-Teacher \
    --env.scene.num-envs 1024 --agent.logger tensorboard --log-root runs/sim2real
python -m mjlab_gen3_lite.export --checkpoint runs/sim2real/gen3_lite_t1_teacher/<run>/model_<n>.pt --out exports/teacher_t1
```

Three things checked while building it:

- **Kinematics.** The model's `tool_frame` agrees with the driver's URDF to under 1 µm
  over 200 random poses.
- **Gripper convention.** The driver's gripper joint runs 0.0 open to 0.85 closed. The
  restock model's joint of the same name runs the other way (0.96 open): the ROS 2 URDF
  flips the axis. They agree on finger separation with model angle = 0.96 − driver
  value, which the scene applies. The distal links follow the restock model's coupling,
  which differs from the URDF's.
- **Gripper reading at grasp differs between simulators.** Closed on the 6 cm cylinder
  the gripper reads about 0.43 here and about 0.48 in the Genesis scene, which maps the
  driver's 0.85 onto the fully closed model angle (−0.09) where this scene follows the
  URDF geometry (0.11). The real value is not known; measure it in G7 (close on the
  cylinder, read `gripper.pos`) and randomize around it in training. Until then a
  policy that keys on the exact reading may not carry over.
- **The cylinder must be a mesh.** MuJoCo Warp gives a primitive cylinder one contact
  point against a box or mesh. Standing on the shelf it rocked by 2° at 12 to 40 mm/s
  and never came to rest. As a 24-sided convex prism it rests (0.2 mm/s, 0.1°).

**Held start states (training only).** `tasks.py` starts half of the training episodes
from states recorded by `reset_states.py` in which the gripper already holds the
cylinder: half of those in the air (lifted, in transit, over the shelf), half set down
on the shelf with the gripper still closed. These are the plan's Stable Grasp and
Near-Goal reset families, sampled uniformly. They exist because a teacher trained only
from the table never learned to let go (see gate G4 below). Under random actions,
success is reached from 55 of 139 on-shelf starts, 31 of 117 in-air starts and 0 of 256
table starts. The file `mjlab_gen3_lite/t1_reset_states.npz` records the scene it
was made in and is refused in another; evaluation never uses it.

**Gate G1b, measured** (256 starts over the start region, prism object):

| Physics step | Scripted pick and place succeeds and holds | Median time | Commands joint-capped | IK rejected |
| --- | --- | --- | --- | --- |
| 2.5 ms × 40 | 256 of 256 | 8.1 s | 2.7% | 0 |
| 1.25 ms × 80 | 256 of 256 | 8.1 s | 3.0% | 0 |

The two step sizes agree, so training uses 2.5 ms. With the primitive cylinder the same
script reached success in every start but held it in only 83% (2.5 ms) and 63%
(1.25 ms), because the placed cylinder kept moving.

**Gate G2, second half, measured.** The joint commands of 64 scripted rollouts (9,600
commands) replayed through the real mesh guard: none blocked.

```bash
python -m mjlab_gen3_lite.check_scripted_grasp --num-envs 64 --dump rollouts.npz     # mjlab-spike
python -m sim2real_gen3_lite.guard_replay rollouts.npz --kortex ~/workspace/ros2_kortex_ws/src/ros2_kortex   # lerobot-ros-06
```

Repeat this on teacher rollouts before any real-arm trial: a learned policy will use
motions the script does not.

**Gate G4, the state teacher** (PPO, 1,024 environments, 600 iterations, about 75
minutes on the RTX 3080 Ti). Five runs; the first three failed and are kept in
`runs/sim2real/` for the record.

| Run | Change | Result |
| --- | --- | --- |
| 1, 2, 3 | table starts only; three versions of the reward for letting go | carries the cylinder to the shelf and holds it there, 0% success. Not a reward problem: while holding, the gripper output sat at −0.93 against an "open" threshold of +0.33 with exploration noise 0.26, so "open" was never sampled |
| 4 | half the episodes start from the held states (above) | 512 of 512 table starts succeed and hold (95% interval 99.3 to 100%), median 3.9 s, also with the training noise on. Guard replay: 0 of 19,200 commands blocked |
| 5 | run 4 plus gripper speed randomized over 0.27 to 2.9 units/s | 512 of 512 table starts (99.6% with the training noise on). At fixed gripper speeds of 0.27, 0.40, 0.81, 1.9 and 2.9 units/s: 100, 100, 100, 100 and 99.6%. Guard replay: 0 of 19,200 blocked |

```bash
python -m mjlab_gen3_lite.evaluate --policy-dir runs/sim2real/exports/teacher_t1 --num-envs 512 --dump rollouts.npz
```

`evaluate` runs the exported `policy.pt` (the file the robot runs) from table starts
only. The gate asks for 90% under full randomization; what is randomized so far is
observation noise, command timing, the arm's start and the gripper speed, so this is
G4 at the present level of randomization, to be repeated when G3 gives ranges for the
controller.

**Gate G6, the same policy file in Genesis** through the real `Gen3LiteHil` class and
the real mesh guard, at 10 Hz in real time (gate: 80%):

| Policy | Genesis as shipped (gripper about 1.7 to 2.6 units/s at first) | Notes |
| --- | --- | --- |
| run 4, iteration 300 | 43 of 50 (17 of 20, then 26 of 30; 95% interval 74 to 93%) | 0 guard blocks, success in about 4.9 s |
| run 4, iteration 599 | 0 of 50 | closes the gripper while still descending, above the cylinder |
| run 4, iteration 599, Genesis gripper slowed (`--robot.genesis_finger_kv=80`) | 12 of 20 | |
| run 5, iteration 599 | 0 of 50 | closes 4 cm above the grasp height it uses in mjlab |

The gap is the gripper model, in more than one way. First, speed. The restock model's gripper closes at 0.40 units/s (its
force limit over its damping), Gazebo's at about 0.6 (1.4 s to close), Genesis's about
five times faster than the restock model's, and nobody has measured the real one. Trained longer, run 4 learned to start closing a second before
the fingers reach the cylinder, which only works at the speed it trained on.
Slowing Genesis's gripper brought it back from 0 of 50 to 12 of 20. The same
checkpoint in mjlab with the gripper made 2, 5 and 10 times faster succeeds in 29%,
22% and 17% of starts (iteration 300: 100%, 99%, 99%). Three consequences, all in the
code now: training randomizes the gripper speed (`T1Options.gripper_damping_scale`),
the system identification recording measures the real one, and `evaluate` takes
`gripper_damping_scale` so a checkpoint can be tested at fixed speeds before it leaves
the simulator.

Second, the shape of the response. Randomizing the speed (run 5) made the teacher
robust to speed inside mjlab and no better in Genesis. With the speed unknown, it
learned to give one early "close" command and read how far the gripper moved. The
restock gripper moves at a constant, force-limited rate; Genesis's is a position
controller that jumps 0.24 in the first 0.2 s and then slows. Run 5 misreads that,
closes at a tool height of 0.115 m where it uses 0.073 m in mjlab, and never holds the
cylinder. Third, the reading when closed on the cylinder differs (0.45 against 0.48).

What this says about the next step: do not widen the randomization until one of the
simulators' grippers is known to be right. The two simulators disagree with each other
and neither has been compared with the real gripper, so the measurement in G3 (speed and
delay from the fit, the shape of the response from the recorded trace) and in G7 (reading when closed on the cylinder) comes
first; then both gripper models are set to it and G6 is run again. The iteration-300
policy passes because it is less specialized, not because it is known to be right:
it waits for the fingers to arrive before closing.

```bash
LEROBOT_ENV=lerobot-ros-genesis . gen3_lite_env.sh     # on this workstation: conda activate lerobot-ros-genesis
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_genesis.json \
    --policy_dir=runs/sim2real/exports/teacher_t1 --run.dir=runs/sim2real/g6_teacher --run.confirm_motion=true
```

The exports from these runs are in `runs/sim2real/exports/` (not tracked by git):
`teacher_t1` is run 5 at iteration 599, `teacher_t1_run4_300` and `teacher_t1_run4_599`
are run 4. None of them is cleared for the arm.

Arm lag also differs between the two simulators: the reference led the measured tool
far enough to be clipped on about 10% of commands in Genesis against 0.04% in mjlab.
That is the controller model, which G3 will pin down.

## Gate status

| Gate | Status |
| --- | --- |
| G0 instrument check on the arm | done 9 Dec 2026: `docs/GEN3_LITE_REAL2SIM_RESULTS.md` |
| G1 simulator choice | done: mjlab on MuJoCo Warp |
| G1b T1 scene, scripted grasp, stability, step size | passed (above) |
| G2 command path parity, guard replay | passed, for the scripted and the teacher rollouts |
| G3 system identification | measured 9 Dec 2026. Streaming yaml passes (95th percentile 1.6 mm held out, 2.0 to 2.4 mm on the replays); stock yaml fails on a constant 3.7 mm settled offset (5.4 mm). Gripper 1.52 units/s. `docs/GEN3_LITE_REAL2SIM_RESULTS.md` |
| G4 teacher on T1 | passed at the present level of randomization (above); repeat with G3's ranges |
| G6 sim-to-sim in Genesis | the control path transfers (contract matched, commands 100 ms apart, 0 guard blocks); one checkpoint passes (43 of 50) and the two converged ones fail (0 of 50) on the gripper model. Open until the real gripper is measured |
| G5 student, G7 to G9 on the arm | not started |

## Not built yet

- The success-gated sampler and the Reaching reset family (arm anywhere in the tool
  box). The two held families exist, sampled uniformly.
- Domain randomization beyond observation noise and command timing (contact, mass, gains
  and delay wait for G3).
- The RGB student: cameras in the scene, distillation, the image half of the contract in
  use. The contract and `preprocess_image` are ready for it.
- The reachability computation for the start region. The region in `t1_task.py`
  (12 × 8 cm) was set by hand, clear of the shelf, and the scripted check covers it.
- Fitting the guard proxy's spheres. The tool-frame-only default passed the replay for
  top-down motion in the task box.
- T2 (socket insertion).

# Gen3 Lite sim-to-real: what is built and how to run it

The plan is `plans/gen3-lite-sim2real-lab-plan-2026.md`. This page is the working
reference for the code on branch `sim2real_gen3_lite`: what each piece does, the command
for each step, which machine it runs on, and which gates have a measured result.

**Safety.** The operator runs every command that moves the arm, with a hand on the
emergency stop. The entry points that can move it (`policy_runner`, `sysid.record`,
`marks`, and the existing HIL-SERL ones) refuse to start on a real arm without
`--run.confirm_motion=true`. Nothing here changes the default limits in
`Gen3LiteHilConfig`.

**The arm runs on the streaming controller yaml**
(`config/gen3_lite_ros2_controllers_streaming.yaml`). The training simulator is
calibrated to recordings made under it (section 6), and the stock yaml fails gate G3. A
policy exported from here must not be run under the stock yaml; nothing in the code can
see which yaml the driver was launched with, so the operator checks it.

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
| `mjlab_gen3_lite.real2sim` (the training simulator against recordings) | yes, CPU | needs mjlab and the restock model |
| `sysid.record`, `marks`, anything against Gazebo or the real arm | no | yes, operator |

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
(`--runner.accept_mismatch`), which is printed and logged, on the fake arm only (it has
no guard); on any other robot type the runner refuses the option.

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
    --policy_dir=config/sim2real/policies/teacher_t1_run6 --run.dir=runs/fake_check

# the state teacher on the real arm (arm R0). The operator runs this.
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_real_teacher.json \
    --policy_dir=config/sim2real/policies/teacher_t1_run6 --run.dir=runs/r0_teacher --run.confirm_motion=true

# the same checks and nothing else: connects to nothing, moves nothing
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_real_teacher.json \
    --policy_dir=config/sim2real/policies/teacher_t1_run6 --runner.check_only=true
```

**Order.** The runner loads the policy, checks the contract against the configuration,
runs the policy once to check what it returns, and checks its own settings against the
contract (privileged inputs, the marks, the shelf position), all before it connects; a
mismatch ends the run with the arm untouched (`start`, tested on a fake arm that homes
on connect). `--runner.check_only=true` stops there. The shipped policy and
`t1_real_teacher.json` pass these checks in the tests, against the test URDF; Kinova's
xacro for the arm with its gripper has the same kinematic signature, and the URDF the
driver generates on the robot machine has not been compared yet (step 0 of
`docs/GEN3_LITE_ARM_SESSION_2.md`). Then it connects, goes to the reset pose, and runs observe, policy,
`send_action` at the control rate.

**The way to the reset pose** (`route.py`). The straight joint path from Kinova's home
pose to the top-down reset pose takes the tool 9.6 cm outside the guard box, and the
guard stopped the first run on the arm there. Every entry point now plans the move
before commanding it: the straight path is checked against the robot's own guard from
the measured pose; if it is blocked, the path through the configuration's `reset_via`
pose (arm folded, wrist straight) is checked; if that is blocked too, nothing is
commanded and the message says where the path leaves the workspace.
`config/sim2real/t1_real_teacher.json` and `t1_sysid.json` carry `reset_via` and turn
`home_on_connect` off, so connecting never moves the arm; the runner, the recorder and
`marks` refuse a `gen3_lite_hil` configuration that leaves it on, because that move
(straight to Kinova's home pose) is made by `connect()` with no check before it. The
check samples the path more finely than the move does, uses the gripper as measured for
the start and open for the path as the move does, and checks the second leg again from
where the arm stopped.
`tests/test_sim2real_route.py` runs the shipped configurations through the mesh guard
from Kinova's home pose. Commands are sent one control period apart and never
closer: the robot's speed limit is on wall-clock time, so a command sent early is
shortened. The policy is warmed up before the first command for the same reason.
`steps.csv` has one row per command (observation, action, applied action, send interval,
observation-to-command latency, limit counters); `episodes.csv` one per episode.

For a state teacher on the real arm there is no camera, so the object position comes
from `KnownStartObject` (`known_start.py`): the object starts on a measured grid mark
and is taken to move with the tool from the step the gripper, asked to close, stopped
partway. It stays where it was when the gripper is asked to open, or when the fingers
close the rest of the way (it slipped out). Once held, the object is put at the
contract's `held_offset` from the tool point: where the exported policy carries the
cylinder in simulation, measured by `export`. Without that the tracker assumed the
cylinder stood on its mark until the fingers stopped, and a teacher that closes the
gripper while still moving drags it 2 to 3 cm first (found in the rehearsal, section 6). The operator places the object on the mark the runner names and scores each
episode. `mjlab_gen3_lite.evaluate --privileged known_start` runs the same class in
simulation (section 6, gate G4).

**The marks** (`marks.py`). The teacher is told positions in the arm's base frame, so the
shelf and the marks are placed with the arm, not a tape measure:

```bash
# The operator runs this. It moves the arm.
python -m sim2real_gen3_lite.marks --config_path=config/sim2real/t1_real_teacher.json \
    --policy_dir=config/sim2real/policies/teacher_t1_run6 --run.confirm_motion=true
```

The tool stops above the middle of the shelf's top and above two of its edges for the
operator to slide the shelf under. Then, for each mark of the contract's evaluation
grid, the open gripper comes down around the spot, the operator stands the cylinder
between the fingers, the gripper closes on it, opens and rises, and the operator draws
around the base. Closing centres the cylinder between the fingers but not across the
pads' width, and the reading shows which: 0.570 to 0.575 centred, 0.60 to 0.61
off-centre on the arm. At 0.59 or more the tool does not set the mark. The arm is commanded nothing while it waits for
Enter (tested at the real limits on a lagging arm), and before it moves at all the
contract is checked against the configuration and every stop against the tool box. `--marks.marks='[0,5,10]'` does only those marks;
`--marks.shelf=false` skips the shelf.

## 4. System identification (`sim2real_gen3_lite/sysid`)

```bash
# on the robot machine, operator; about 40 s of small moves within 5 cm of the reset pose,
# then the EMPTY gripper closes and opens twice (--gripper_cycles=0 to skip)
python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json \
    --out=recordings/sysid_streaming_a.npz --note="streaming controller yaml" --run.confirm_motion=true

# anywhere
python -m sim2real_gen3_lite.sysid.fit recordings/sysid_streaming_a.npz recordings/sysid_streaming_b.npz \
    --urdf tests/fixtures/gen3_lite.urdf --out config/sim2real/sysid_streaming.json
```

The recorder goes to the reset pose by the checked route (section 3) and returns to it
when the recording is done: the plan undoes the steps it commanded, the robot class
shortens some of them, and on the arm the plan ended 2 to 3 cm from where it began. A
return move that fails does not lose the recording: it is saved, and the command ends
with an error that says the arm is not at the reset pose.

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

**Run on the arm on 9 Dec 2026**: `docs/GEN3_LITE_REAL2SIM_RESULTS.md`. Under the
streaming yaml the fitted model is within 1.6 mm (95th percentile) of the arm on held-out
motion and 2.0 to 2.4 mm on the teacher replays; under the stock yaml it fails the gate
on a constant settled offset.

**Rehearsed** before that: `tests/test_sim2real_sysid.py` records through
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

The arm, gripper, finger contact values and gains come from the restock model in
`kinova_restock_10hz` (set `KINOVA_RESTOCK_ASSETS` if it is not at
`~/workspace/kinova_restock_10hz/kinova_restock/assets`), with the joint and finger
damping set from recordings of the real arm (next heading). The scene is built in code:
base at the world origin, table top at z = 0, the cylinder and shelf from
`sim2real_gen3_lite/t1_task.py`. The cylinder is the lab's: 5.08 cm across, 8.6 cm tall.
Its mass has not been weighed; 85 g is a guess and training varies it from half to two
and a half times that.
The real bench's table is 3.7 cm below the bottom of the arm's base, so on the bench the
cylinder and the shelf stand on a 3.7 cm riser. The policy's action goes through `EeDeltaAction`, which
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

# the reset comparison (below): the pool, a probe of it, one arm, and the curves
python -m mjlab_gen3_lite.reset_states --bank mjlab_gen3_lite/t1_bank.npz  # re-record the pool after a scene change
python -m mjlab_gen3_lite.reset_states --probe mjlab_gen3_lite/t1_bank.npz # a random policy from each family
WANDB_MODE=disabled python -m mjlab_gen3_lite.train Gen3Lite-T1-Bank-SGS \
    --env.scene.num-envs 4096 --agent.seed 1 --agent.max-iterations 600 --agent.logger tensorboard  # writes to runs/sim2real
python -m mjlab_gen3_lite.compare runs/sim2real/gen3_lite_t1_bank_*/* --out curves.json
```

### Calibration to the real arm (`mjlab_gen3_lite/real2sim.py`)

`sysid.fit` fits a controller model to the recordings. That model is not what trains:
the scene's arm is MuJoCo position actuators behind an emulated trajectory controller,
so the scene itself is replayed against the recordings, on the CPU, with the commands
that were sent to the real arm.

```bash
conda activate mjlab-spike
python -m mjlab_gen3_lite.real2sim recordings/sysid_streaming_a.npz recordings/sysid_streaming_b.npz \
    --validate recordings/replay_streaming_*.npz --gripper recordings/gripper_empty_a.npz      # check; add --fit to refit
```

| | Restock model as shipped | Calibrated (`assets.py`) | Real arm, streaming yaml |
| --- | --- | --- | --- |
| Lag behind a moving command, per joint | 50 ms on every joint | 31, 21, 27, 22, 21, 22 ms | 20 to 32 ms (`sysid.fit`) |
| Tool error against the arm, 95th percentile, excitation recordings | 2.4 to 2.5 mm | 1.8 mm | |
| The same on the five teacher replays (not fitted to) | 4.2 to 4.4 mm | 2.0 to 2.3 mm | |
| Gripper speed, driver units/s | 0.40 | 1.50 | 1.52 |
| Gripper reading against the recorded close and open | | RMS 0.016, at most 0.055 | |
| Reading closed on the cylinder, centred, fingers on its top 3 cm | | 0.571 | 0.570, 0.575, 0.575 |
| Reading fully closed and fully open | 0.85 and 0.0 | 0.83 and −0.04 | 0.830; −0.07 after opening, relaxing to about −0.02 |

What was changed is two sets of numbers: `ARM_DAMPING_SCALE` (the lag of a position
actuator behind a ramp is its damping over its gain; the gains are untouched) and
`FINGER_DAMPING_SCALE` (the fingers move at their force limit over their damping). The
reading on the cylinder needed no tuning. The gate is G3's, 5 mm at the 95th percentile
on every recording, and `mjlab_gen3_lite/tests/test_real2sim.py` holds the scene to it.
The stock yaml's recordings are not used: the scene is calibrated for the streaming
yaml only.

Training varies each of these around the calibrated value, per environment
(`tasks.training_options`): arm damping × 0.7 to 1.4 (one factor for the whole arm), a
command delay of 0 to 10 ms, a constant joint command offset up to 0.003 rad (the
settled offset measured under the streaming yaml is 0.05° to 0.1°), finger damping
× 0.75 to 1.35 (1.1 to 2.0 units/s), the open reading 0 to −0.08 and the closed stop
0.81 to 0.85, the cylinder's mass × 0.5 to 2.5, the finger pads' friction × 0.4 to 1.0,
and the object position the teacher is told off by up to 8 mm in x and y (the arm run
tells it a mark, not a measurement). Evaluation uses the calibrated scene as it is
unless `--conditions training` is given. A GPU test checks that each of these lands on
what it names.

Three things checked while building it:

- **Kinematics.** The model's `tool_frame` agrees with the driver's URDF to under 1 µm
  over 200 random poses.
- **Gripper convention.** The driver's gripper joint runs 0.0 open to 0.85 closed. The
  restock model's joint of the same name runs the other way (0.96 open): the ROS 2 URDF
  flips the axis. They agree on finger separation with model angle = 0.96 − driver
  value, which the scene applies. The distal links follow the restock model's coupling,
  which differs from the URDF's.
- **Gripper reading at grasp.** Before the arm session the two simulators disagreed
  (about 0.43 here and 0.48 in Genesis on a 6 cm cylinder) and the real value was not
  known. Measured on the lab's 5.08 cm cylinder it is 0.570 to 0.575 centred and 0.60 to
  0.61 off-centre; this scene reads 0.571 in the same pose (table above). How a policy
  holds the cylinder moves the reading by more than that (a teacher's grasp reads about
  0.64), which is the reason for the ± 0.03 the write-up asked for and for the friction
  and reading randomization.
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

### The reset bank and Success Guided Sampling (`bank.py`, `sgs.py`)

Built 11 Dec 2026 for the plan's simulation-only question: do reset families, and
Success Guided Sampling (SGS) over them, beat starting from the reset pose at this
scale? Built and tested; **the comparison itself has not been run.** The runs are to be
done on the RTX 3060 machine, which is free: `docs/HANDOFF_2026-12-11.md`.

**The pool.** `mjlab_gen3_lite/t1_bank.npz` holds 1,024 states of each of four
families. A training run uses the first quarter-of-its-environments of them, the same
states whatever it draws from.

| Family | What it is | How it is made |
| --- | --- | --- |
| `start` | arm at the reset pose, cylinder standing in the start region | positions from a scrambled Sobol sequence (`scipy.stats.qmc`), so the first n cover the region evenly when n is a power of two |
| `reaching` | open gripper anywhere in the tool box, cylinder standing in the start region, untouched | driven there through the command path (across at reset height, then down); kept when the tool arrived and the cylinder did not move: 1,715 of 2,048 targets |
| `grasp` | cylinder in the closed gripper, off the table | the scripted pick and place, as for the held start states |
| `near_goal` | cylinder set down on the shelf, gripper still closed | the same |

Every recorded state is then loaded the way an episode loads it and left for 2 s with
no command; it is kept if the tool and the cylinder each stay within 2 mm
(`reset_states.stays_put`, the check OmniReset applies to its reset states). That
dropped 13 of 1,152 reaching states, in which the open gripper was leaning on
something, and none of the others.

What the pool is like, one episode per state:

| Policy | start | reaching | grasp | near_goal |
| --- | --- | --- | --- | --- |
| Random motion and gripper commands, success at the end | 0 of 269 | 0 of 250 | 1% | 6% |
| The same, success at some step | 0 | 0 | 19% | 29% |
| Scripted pick and place | | 1,023 of 1,024 | | |
| The teacher exported for the arm (run 6, iteration 300) | 269 of 269 | 69% of 2,048 | 249 of 249 | 256 of 256 |

So the easiest family gives a random policy something to learn from, and every
reaching state can be solved. The exported teacher, which never started anywhere but
the reset pose or with the cylinder in hand, fails three in ten of the reaching states:
it solves 92% when the tool starts above 18 cm, 58% when it starts lower, and 50%
when it starts more than 10 cm from the cylinder. On the arm it always starts from the
reset pose, so this does not touch arm R0; it does mean it would not recover from
being moved mid-episode, and it gives T1 the headroom the comparison needs.

**The sampler.** From Zhang et al., "A Balanced Data Diet" (CoRL 2026, arXiv
2610.12465), section 3.2 and appendix B.2; no code is released. Each pool state keeps
its last H outcomes, p is their mean, and a state is drawn with probability
softmax(l / max(T, 1)), l = log(max((p + ε)^(κt) (1 − p + ε)^(κ(1−t)), ε) + ε), with
the paper's manipulation values t = 0.5, κ = 1, ε = 10⁻⁴, T = 2. The weight peaks at
half-solved states; never-solved and always-solved ones are drawn at 14% of that
rate. The test reproduces the seven weights in the table on the paper's project page
to two decimals. Two things are decided here because the paper does not say or does not
fit:

- A state with no outcome yet counts as p = t, so it is drawn at the highest rate
  until it has been tried. (Prioritized Level Replay also draws unseen levels first;
  Isaac Lab's sampler counts them as never solved.)
- H is 25, not the paper's 100. The pool is a quarter of the number of environments,
  which is 0.85 visits per state per iteration; 100 outcomes would be 120 iterations of
  a 600-iteration run, and a state the policy had learned would go on counting as
  unsolved for a fifth of training. It is `tasks.bank_options(history=...)`.

**Against public code** (read 11 Dec 2026; the paper's own code is still "coming
soon"):

| Code | What it does | Taken from it, or why not |
| --- | --- | --- |
| Isaac Lab `isaaclab.envs.reset` (`ResetStateSampler`, `BetaSamplingScoreCfg`); its documentation credits one of the paper's authors | Per-state ring of the last 50 outcomes; weight = 0.0501 + 0.25 × the same bump scaled to 1 at its peak (κ = 2), no ε and no temperature; an untried state counts as never solved; `valid=False` keeps an unfinished episode out of the history | The bump here is the same curve (a test holds the two together). Taken: the `valid` flag, below. Kept from the paper: its ε and T, since the paper is what the comparison is of; the cost is that the floor (14% of the peak) is ε^(κt/T) and not a number one sets |
| UWLab OmniReset (`MultiResetManager`) | Four families of 10,000 states at fixed 25% each, a state drawn uniformly; success tracked per family over 100 episodes; a state is recorded only if it is stable at the end of a 2 s episode with no arm command (speed, drift and penetration limits) | This pool's `Bank-Uniform` arm is that draw. Taken: the 2 s check, above. Not taken: its non-grasp families start with the gripper open or closed at random; here `reaching` is always open |
| Prioritized Level Replay, DCD, JaxUED | Score per level (overwritten by the latest episode by default), rank or power transform with a temperature, optionally mixed with a staleness term; levels not yet seen are drawn before replay starts (DCD, JaxUED) or alongside it (PLR) | Dividing the logit by T is their power transform. No staleness term here: the floor already sends 14% of the peak rate to every state |
| Sampling For Learnability | In its Minigrid configuration: rolls the policy out on 25,000 fresh levels every 100 updates, keeps the 1,000 with the highest p(1 − p), half the environments draw from those and half from fresh levels; unfinished episodes are not counted | At κt = κ(1 − t) the bump is p(1 − p) to a power: with the values here, (p(1 − p))^(1/4). A fixed pool has no fresh levels to mix in |
| mjlab's own motion-tracking sampler (`tasks/tracking/mdp/commands.py`) | Failure counts per time bin of the motion, averaged over time and optionally over neighbouring bins, plus a uniform floor | Its bins have neighbours; pool states do not |

**In the scene.** mjlab's curriculum hook runs for each environment whose episode has
ended, on its final state and before the reset: `t1.bank_outcomes` gives that outcome
(the same success-at-the-end the training log reports) to the pool state the episode
started from. An episode that did not get its full time is left out: rsl_rl starts
training with every environment's clock at a random time, and until 11 Dec 2026 each
environment's first, shortened episode went into the histories. The reset event
`t1.reset_from_bank` then draws the next state. The
training log gets, per family, the success rate and the share of draws
(`Curriculum/bank/...`), the median visit count, and how many states the draws are in
effect spread over.

**The three arms** are tasks that differ in nothing but the draw: `Gen3Lite-T1-Bank-Start`
(the `start` family only), `-Uniform` (all four, equally) and `-SGS`. The scene, its
randomization and PPO are the teacher's.

**The measure.** The arms train from different starts, so their training logs do not
compare. `mjlab_gen3_lite.compare` takes every checkpoint (one per 50 iterations) and
runs 256 episodes from table starts and 256 from reaching states no training pool
used, in the calibrated scene. On the shared workstation that is 3.5 minutes a
checkpoint.

**Checked so far.** A 30-iteration run of the SGS arm at 1,024 environments: by then
the near-goal states were solved 96% of the time and drew 47% of the episodes, grasp
24% and 23%, and the two unsolved families 15% each. On the RTX 3080 Ti while it was
shared with other jobs: 15 s an iteration at 1,024 environments (2,300 steps/s) and
22 s at 4,096 (5,800 steps/s, 3.3 GB), so 600 iterations at 4,096 is under 4 hours a
run and the nine runs of the plan about a day and a half. That run was before the
pool was re-recorded and before shortened episodes were left out (both 11 Dec 2026).
After both, a 12-iteration run on the CPU (64 environments, a pool of 16 states)
trained end to end: no outcome was recorded in the first four iterations, while every
environment was in its shortened first episode, and all 16 states had been tried by
iteration 10.

**Gate G1b, measured** (256 starts over the start region, prism object, the 6 cm
cylinder the scene had until 10 Dec 2026):

| Physics step | Scripted pick and place succeeds and holds | Median time | Commands joint-capped | IK rejected |
| --- | --- | --- | --- | --- |
| 2.5 ms × 40 | 256 of 256 | 8.1 s | 2.7% | 0 |
| 1.25 ms × 80 | 256 of 256 | 8.1 s | 3.0% | 0 |

The two step sizes agree, so training uses 2.5 ms. With the primitive cylinder the same
script reached success in every start but held it in only 83% (2.5 ms) and 63%
(1.25 ms), because the placed cylinder kept moving.

In the calibrated scene with the lab's cylinder (10 Dec 2026) the script succeeds and
holds in 256 of 256 starts at both step sizes, median 6.8 s, 0.4 to 0.5% of commands
joint-capped, none IK-rejected. The closed fingertips sit 1.9 cm below the centre of
the thinner cylinder, so the script now places by the measured height of the cylinder
in the hand; with the old fixed offset it left the cylinder hovering 2.3 cm above the
shelf (13%).

**Gate G2, second half, measured.** The joint commands of 64 scripted rollouts (9,600
commands) replayed through the real mesh guard: none blocked, in the old scene and in
the calibrated one.

```bash
python -m mjlab_gen3_lite.check_scripted_grasp --num-envs 64 --dump rollouts.npz     # mjlab-spike
python -m sim2real_gen3_lite.guard_replay rollouts.npz --kortex ~/workspace/ros2_kortex_ws/src/ros2_kortex \
    --robot-config config/sim2real/t1_real_teacher.json                                # lerobot-ros-06
```

`--robot-config` builds the guard from that file's robot block, so no-go boxes added
for the bench are part of the replay.

Repeat this on teacher rollouts before any real-arm trial: a learned policy will use
motions the script does not.

**Gate G4, the state teacher** (PPO, 1,024 environments, 600 iterations, about 75
minutes on the RTX 3080 Ti when nothing else is on it). Six runs; the first three
failed and are kept in `runs/sim2real/` for the record. Runs 1 to 5 were in the scene
before calibration (6 cm cylinder, restock arm and gripper as shipped).

| Run | Change | Result |
| --- | --- | --- |
| 1, 2, 3 | table starts only; three versions of the reward for letting go | carries the cylinder to the shelf and holds it there, 0% success. Not a reward problem: while holding, the gripper output sat at −0.93 against an "open" threshold of +0.33 with exploration noise 0.26, so "open" was never sampled |
| 4 | half the episodes start from the held states (above) | 512 of 512 table starts succeed and hold (95% interval 99.3 to 100%), median 3.9 s, also with the training noise on. Guard replay: 0 of 19,200 commands blocked |
| 5 | run 4 plus gripper speed randomized over 0.27 to 2.9 units/s | 512 of 512 table starts (99.6% with the training noise on). At fixed gripper speeds of 0.27, 0.40, 0.81, 1.9 and 2.9 units/s: 100, 100, 100, 100 and 99.6%. Guard replay: 0 of 19,200 blocked |
| 6 (10 Dec 2026) | the calibrated scene, the lab's cylinder, and the randomization under "Calibration to the real arm" | table below. Stopped at iteration 433 (the GPU was shared: 2.5 h); iteration 300 is exported to `config/sim2real/policies/teacher_t1_run6` |

Run 6, table starts only, 256 episodes per row, the exported policy file:

| Condition | Iteration 200 | Iteration 300 (exported) | Iteration 400 |
| --- | --- | --- | --- |
| Calibrated scene, told the true object position | 256 | 256 | 256 |
| Training randomization | 254 | 255 | 255 |
| Arm at its slowest and fastest (damping × 1.4, × 0.7) | 256, 256 | 256, 256 | 256, 256 |
| Gripper at its slowest and fastest (× 1.35, × 0.75) | 256, 256 | 256, 256 | 256, 256 |
| Cylinder at 0.5 and 2.5 times the mass | 256, 256 | 256, 256 | 256, 256 |
| Finger friction × 0.4 | 256 | 256 | 256 |
| **As on the arm (`--privileged known_start`)**: cylinder on its mark | 254 | 256 | 256 |
| up to 8 mm off its mark | 255 | 256 | 256 |
| up to 12 mm off its mark | 250 | 253 | 255 |
| up to 8 mm off, with the training randomization | 238 | 255 | 255 |
| on the five marks the arm run uses, up to 5 mm off | 250 | 255 | 256 |

Iteration 300: median time to success 3.7 s. Before the first success 3 to 5% of its
commands meet the per-joint step cap and 1 to 3% the lead limit; none is clipped by the
tool box in the calibrated scene. Guard replay with the guard of
`config/sim2real/t1_real_teacher.json`: 0 of 60,900 commands blocked (calibrated,
randomized and mark starts). Iterations 300 and 400 are equal within the counts; the
earlier one is exported, for the reason gate G6 gave (a longer-trained teacher is more
specialized, not safer). Iteration 200 pushes against the tool box for the rest of each
episode after it succeeds; 300 does not.

```bash
python -m mjlab_gen3_lite.evaluate --policy-dir config/sim2real/policies/teacher_t1_run6 --num-envs 256 --dump rollouts.npz
python -m mjlab_gen3_lite.evaluate --policy-dir config/sim2real/policies/teacher_t1_run6 --conditions training
python -m mjlab_gen3_lite.evaluate --policy-dir config/sim2real/policies/teacher_t1_run6 \
    --privileged known_start --placement-error-mm 8 --marks 0 3 16 19 9
```

`evaluate` runs the exported `policy.pt` (the file the robot runs) from table starts
only. The gate asks for 90% under full randomization. Randomized now: observation
noise, command timing and delay, the arm's start and lag, a joint command offset, the
gripper's speed and end readings, the cylinder's mass, the finger pads' friction, and
the position the teacher is told. Not randomized: the cylinder's size, the shelf's
size and position, table and shelf friction, and the contact solver's settings.

**What the rehearsal of the arm run found.** `--privileged known_start` feeds the
teacher from the robot side's `KnownStartObject`, as the runner will on the arm.

The teacher closes the gripper while the tool is still moving sideways (4 to 6 cm/s) and
pushes the cylinder along the table before it lifts it: a median 28 mm at iteration 200
and 16 mm at iteration 300. The tracker assumed the cylinder stood on its mark until the
gripper's stall was confirmed, so it told the teacher a position that far off for the
rest of the episode, and the cylinder was set down at the shelf's edge. At iteration 200
that cost 17 episodes of 256 with the cylinder up to 8 mm off its mark, and 50 with the
training randomization on top.

The tracker now puts a held cylinder at the offset from the tool point at which the
policy carries it in simulation (`start_region.held_offset` in the contract, measured by
`export`). The same checkpoint then loses 1 and 18, and the table above is with this
tracker. For the exported teacher the offset is 4.5 cm below the tool point: it grips
the top 3 cm of the cylinder, as the session on the arm did.

This was found because the rehearsal existed. On the arm it would have looked like a
sim-to-real gap.

The first row of the table says what the teacher can do with a perfect object position;
the last five say what arm R0 can show. R0's result is bounded by the tracker, the
placement of the marks and the real held offset, not only by dynamics and contact.

**Gate G6, the same policy file in Genesis** through the real `Gen3LiteHil` class and
the real mesh guard, at 10 Hz in real time (gate: 80%). These are the runs of 8 Dec
2026, with the teachers trained before the arm was measured. The Genesis scene has not
been calibrated to the recordings (its arm gains imply about 100 ms of lag against the
measured 20 to 32 ms, and its gripper's response has the wrong shape), so since 10 Dec
it is a second opinion and not a gate for the state teacher: what G6 was for, the
control path through the real class, is now tested by replaying the teacher's motions
on the arm itself (`docs/GEN3_LITE_ARM_SESSION_2.md`, steps 2 and 4).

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

What this said about the next step, and what happened: do not widen the randomization
until one of the simulators' grippers is known to be right. The real gripper was
measured on 9 Dec 2026: 1.52 units/s at a near-constant rate, which is the restock
model's shape at 3.8 times its speed. The mjlab gripper is now set to it (above) and
training randomizes around the measurement. The iteration-300 policy passed because it
is less specialized, not because it was known to be right: it waits for the fingers to
arrive before closing.

```bash
LEROBOT_ENV=lerobot-ros-genesis . gen3_lite_env.sh     # on this workstation: conda activate lerobot-ros-genesis
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_genesis.json \
    --policy_dir=runs/sim2real/exports/teacher_t1 --run.dir=runs/sim2real/g6_teacher --run.confirm_motion=true
```

The exports from these runs are in `runs/sim2real/exports/` (not tracked by git):
`teacher_t1` is run 5 at iteration 599, `teacher_t1_run4_300` and `teacher_t1_run4_599`
are run 4. None of them is for the arm: they were trained on the 6 cm cylinder and the
uncalibrated arm and gripper.

Arm lag also differs between the two simulators: the reference led the measured tool
far enough to be clipped on about 10% of commands in Genesis against 0.04% in mjlab.
That is the controller model, which G3 will pin down.

## Gate status

| Gate | Status |
| --- | --- |
| G0 instrument check on the arm | done 9 Dec 2026: `docs/GEN3_LITE_REAL2SIM_RESULTS.md` |
| G1 simulator choice | done: mjlab on MuJoCo Warp |
| G1b T1 scene, scripted grasp, stability, step size | passed (above) |
| G2 command path parity, guard replay | passed, for the scripted and the teacher rollouts; repeated in the calibrated scene for the script (0 of 9,600) and run 6 (0 of 60,900) |
| G3 system identification | measured 9 Dec 2026. Streaming yaml passes (95th percentile 1.6 mm held out, 2.0 to 2.4 mm on the replays); stock yaml fails on a constant 3.7 mm settled offset (5.4 mm). Gripper 1.52 units/s. `docs/GEN3_LITE_REAL2SIM_RESULTS.md` |
| G3 on the simulator that trains | the mjlab scene's arm and gripper are fitted to the same recordings (`mjlab_gen3_lite.real2sim`): 1.8 mm on the excitation recordings, 2.0 to 2.3 mm on the replays, gripper 1.50 units/s, reading on the cylinder 0.571 against 0.570 to 0.575 |
| G4 teacher on T1 | passed with the randomization around G3's values: run 6, iteration 300, 255 of 256 under the training randomization and 255 of 256 fed as on the arm with 8 mm placement error (above) |
| G6 sim-to-sim in Genesis | the control path transfers (contract matched, commands 100 ms apart, 0 guard blocks). Not repeated for run 6: the Genesis scene is not calibrated to the arm, and since 10 Dec it is a second opinion, not a gate for the state teacher |
| G7 replays on the arm | first part done 9 Dec (empty workspace, old teacher). Second part (run 6's motions, empty and with the cylinder) is steps 2 and 4 of `docs/GEN3_LITE_ARM_SESSION_2.md` |
| G8 arm R0 | prepared: step 5 of `docs/GEN3_LITE_ARM_SESSION_2.md`. Not run |
| G5 student, G9 | not started |
| Simulation only: reset families and SGS | built and tested 11 Dec (section 6); the runs are not started |

## Not built yet

- The reset comparison's runs: three arms, three seeds each (the bank, the sampler, the
  arms and the measure exist: section 6). And T2, the harder task the plan wants for it.
- Randomization of the cylinder's size, the shelf, table friction and the contact
  solver. The arm's lag, the gripper, mass and finger friction are randomized around the
  measured values.
- The Genesis scene's arm and gripper set to the recordings, and G6 repeated there.
- A constant per-joint offset in `sysid.fit`, which would bring the stock controller
  yaml inside G3. Not needed while the arm runs the streaming yaml.
- A check, in the ROS 2 backend, that the running trajectory controller has the
  streaming yaml's two parameters. Today the operator checks it.
- The RGB student: cameras in the scene, distillation, the image half of the contract in
  use. The contract and `preprocess_image` are ready for it.
- The reachability computation for the start region. The region in `t1_task.py`
  (12 × 8 cm) was set by hand, clear of the shelf, and the scripted check covers it.
- Fitting the guard proxy's spheres. The tool-frame-only default passed the replay for
  top-down motion in the task box.
- T2 (socket insertion).

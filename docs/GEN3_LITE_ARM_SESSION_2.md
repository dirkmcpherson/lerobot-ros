# Second session on the Gen3 Lite: the teacher's motions, then the teacher

One session on the robot machine (Ubuntu 24.04, ROS 2 Jazzy). It covers the second part
of gate G7 (simulated motions replayed on the arm, with the object) and gate G8 (arm R0:
the state teacher, closed loop, object on known marks). Written 10 Dec 2026, after the
training simulator was calibrated to the recordings of 9 Dec
(`docs/GEN3_LITE_REAL2SIM_RESULTS.md`, `docs/GEN3_LITE_SIM2REAL.md` section 6).

**The operator runs every command that moves the arm, with a hand on the emergency
stop.** Every command below with `--run.confirm_motion=true` moves the arm. Steps 4 and 5
are the first time the arm touches an object under a simulated policy's motion, and
step 5 is the first learned policy on the arm.

Stop and report, before anything else, if a log or a counter suggests the arm went past
a limit; if the arm presses the cylinder or its fingers into the shelf, the riser or the
table; or if a run prints `guard_blocks` above zero.

## What the policy assumes about the bench

The teacher was trained in a scene with these in it. Where the bench differs, the bench
changes or the session waits; the commands do not check any of it.

| Assumption | On the bench |
| --- | --- |
| The driver runs the streaming controller yaml | launch with `controllers_file:=<abs path>/config/gen3_lite_ros2_controllers_streaming.yaml`; check below |
| The surface the cylinder stands on is level with the bottom face of the arm's base | the table is about 3.7 cm lower: stand the cylinder and the shelf on a rigid riser of that thickness that covers x 0.22 to 0.42 m, y 0.02 to 0.31 m in the base frame and cannot slide. Measure the drop from the base's bottom face to the table with a ruler first and write it down (3.7 cm came from the fingertip height, ± 0.3 cm) |
| The cylinder is 5.08 cm across and 8.6 cm tall | the cylinder of 9 Dec. Weigh it and write the mass down (the scene has 85 g, varied from 43 to 213 g in training) |
| The shelf is a rigid block 12 cm (x) by 10 cm (y) by 8 cm tall, its centre at x 0.32, y 0.24 | a box of that size on the riser, placed with the arm in step 3. A box of another size means changing `t1_task.SHELF_SIZE` and retraining, not this session |
| Nothing else is inside the tool box (x 0.24 to 0.40, y 0.04 to 0.28, z 0.05 to 0.24 m) | clear it. Anything rigid within reach goes into `no_go_boxes` in `config/sim2real/t1_real_teacher.json` and `t1_sysid.json`; say so in the hand-back |

## 0. Before the arm moves

```bash
git fetch && git checkout sim2real_gen3_lite && git pull
. gen3_lite_env.sh
pip install -e . --no-deps
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_sim2real_route.py tests/test_sim2real_marks.py \
    tests/test_sim2real_contract_runner.py -q                      # no hardware, about two minutes
```

The policy against the real-arm configuration. This connects to nothing and moves
nothing (it needs the ROS environment sourced, not the driver):

```bash
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_real_teacher.json \
    --policy_dir=config/sim2real/policies/teacher_t1_run6 --runner.check_only=true
```

It should print `Contract 5a881695d6bc matches the robot` and `Check only`. This is the
first time the contract meets the URDF the driver generates on this machine (on the
workstation it was compared with the test URDF and with Kinova's xacro, which agree). If
it lists differences instead, stop here and send the list back: step 5 would refuse the
same way, and `accept_mismatch` is not for the real arm.

The policy, end to end on the fake arm (nothing moves):

```bash
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_fake.json \
    --policy_dir=config/sim2real/policies/teacher_t1_run6 --run.dir=runs/s2_fake_check
```

It should print `Contract ... matches the robot` with one known difference (the fake arm
has no guard) and run two episodes.

Driver, with the streaming yaml, and the check that it took:

```bash
ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=192.168.1.10 launch_rviz:=false \
    controllers_file:=$PWD/config/gen3_lite_ros2_controllers_streaming.yaml
ros2 param get /joint_trajectory_controller interpolate_from_desired_state            # True
ros2 param get /joint_trajectory_controller allow_nonzero_velocity_at_trajectory_end  # True
```

If either reads False, stop: the policy is not for that controller.

## 1. The way to the reset pose, and the empty gripper

Workspace empty, fingers clear. Since 10 Dec the configurations do not home the arm on
connect; the recorder checks its route against the workspace guard and then moves. From
Kinova's home pose it goes through a folded pose (tool near x 0.25, y 0.20, z 0.34) and
then to the reset pose (tool at x 0.30, y 0.15, z 0.20, pointing down). If no route is
clear it moves nothing and says where the path is blocked.

```bash
python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json \
    --arm_plan=false --gripper_cycles=2 \
    --out=recordings/s2_gripper_empty.npz --note="session 2, streaming yaml, empty gripper" --run.confirm_motion=true
```

The gripper closes and opens twice and the arm stays at the reset pose.

## 2. The teacher's motions in an empty workspace

No cylinder, no shelf. Five simulated pick-and-place episodes of the new teacher, one
from each start mark, driven open loop, about 5 s each: down to the mark, close on
nothing, up, across to where the shelf will be, down, open, up. The arm returns to the
reset pose after each.

```bash
for m in 0 3 16 19 9; do
  python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json \
      --robot.ee_bounds_max='[0.40, 0.28, 0.24]' --plan_file=config/sim2real/replay/t1_run6_mark$m.npz \
      --out=recordings/s2_replay_empty_mark$m.npz --note="session 2, streaming yaml, empty" --run.confirm_motion=true
done
python -m sim2real_gen3_lite.sysid.fit recordings/sysid_streaming_a.npz recordings/sysid_streaming_b.npz \
    --validate recordings/s2_replay_empty_mark*.npz --urdf tests/fixtures/gen3_lite.urdf
```

Good: every `Validation` line says `PASS`, and the recorder printed no guard block. If
one replay fails and the others pass, record that mark once more and run the check
again: in rehearsal on a busy workstation one recording had commands up to 2 s late and
failed for that reason alone (5.3 mm; 0.8 mm when recorded again). Keep the robot
machine free of other heavy work during the session. A `FAIL` that repeats means the
arm does not follow this teacher's motion the way the simulator says: stop after this
step and bring the recordings back.

## 3. The shelf and the marks, placed with the arm

The teacher is told where the cylinder starts and where the shelf is, in the base frame,
to a few millimetres. The arm is the ruler.

```bash
python -m sim2real_gen3_lite.marks --config_path=config/sim2real/t1_real_teacher.json \
    --policy_dir=config/sim2real/policies/teacher_t1_run6 --run.confirm_motion=true
```

- **Shelf.** The tool stops 4.5 cm above the middle of the shelf's top, then above the
  middle of its edge at lower y, then above the middle of its edge at lower x. At each
  stop, line the shelf up under the tool point and press Enter. Fix the shelf to the
  riser when it is right (tape will do).
- **Marks 0, 3, 16, 19 and 9** (the four corners and the middle of the 12 by 8 cm start
  region). At each, the open gripper comes down around the spot and waits. Stand the
  cylinder between the fingers, in the middle of the pads' width, take your hand away,
  press Enter. The gripper closes on the cylinder, opens and rises. Draw around the
  cylinder's base, write the mark's number beside it, take the cylinder away, press
  Enter.

Closing centres the cylinder between the fingers, not across them: across the pads'
width it stays where you stood it. The gripper's reading tells which happened. On 9 Dec
a centred cylinder read 0.570 to 0.575 and an off-centre one 0.60 to 0.61 (the
simulator gives 0.571, and 0.60 to 0.63 for 1 to 2 cm off-centre). At 0.59 or more the
tool says the cylinder was off-centre, does not count the mark and asks you to take the
cylinder away without drawing around it. It lists the marks not set at the end; redo
them with `--marks.marks='[9]' --marks.shelf=false`. If a carefully centred cylinder
keeps reading 0.59 or more, write the readings down and raise
`--marks.off_centre_reading`; say so in the hand-back.

The arm is stationary while it waits for Enter and moves as soon as Enter is pressed.

## 4. The teacher's motions with the cylinder and the shelf (G7)

The same five sequences as step 2, now with the shelf in place and the cylinder on the
mark the sequence started from. Open loop: the arm does not react to what happens.

```bash
m=0     # then 3, 16, 19, 9: stand the cylinder on mark $m first
python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json \
    --robot.ee_bounds_max='[0.40, 0.28, 0.24]' --plan_file=config/sim2real/replay/t1_run6_mark$m.npz \
    --out=recordings/s2_replay_object_mark$m.npz --note="session 2, streaming yaml, cylinder on mark $m" --run.confirm_motion=true
```

For each, write down: did the gripper close on the cylinder, did it lift it, did it
reach the shelf, was the cylinder standing on the shelf after the gripper opened. Judge
it before the arm leaves for the reset pose, and take the cylinder off the shelf before
the next run. In simulation all five succeed, and the gripper closes while the tool is
still moving sideways at 4 to 6 cm/s, pushing the cylinder 1.5 to 3 cm along the table
before it lifts it. Expect to see that. A sequence that knocks the cylinder over or
drops it is a result to bring back, not a reason to stop; stop for the reasons at the
top of this page.

## 5. The teacher, closed loop (G8, arm R0)

Only if step 2 passed and at least three of the five replays in step 4 picked the
cylinder up. First one episode, then the twenty.

```bash
python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_real_teacher.json \
    --policy_dir=config/sim2real/policies/teacher_t1_run6 --runner.episodes=1 \
    --run.dir=runs/s2_r0_first --run.confirm_motion=true

python -m sim2real_gen3_lite.policy_runner --config_path=config/sim2real/t1_real_teacher.json \
    --policy_dir=config/sim2real/policies/teacher_t1_run6 \
    --run.dir=runs/s2_r0_teacher --run.confirm_motion=true
```

The runner checks the policy against the robot configuration before it connects; a
mismatch ends it with the arm untouched. Then, for each episode: the arm goes to the
reset pose; the runner names a mark; stand the cylinder on it and press Enter; the
policy runs for up to 15 s; the runner asks whether it succeeded. Success is the
cylinder standing on the shelf with the gripper open and clear of it. Answer, take the
cylinder away, and the next episode starts with the move to the reset pose. Twenty
episodes, four from each mark. The gate is 14 of 20. In simulation, fed the same way
with the cylinder up to 8 mm off its mark, this policy succeeds in 255 of 256.

The policy is not told where the cylinder is after the start: it is told the mark, and
once the gripper has stopped on something it takes the cylinder to be in the hand,
where the simulated policy holds it (its centre 4.5 cm below the tool point: the
fingers on its top 3 cm), and to move with the tool. A cylinder standing more than about
a centimetre off its mark is outside what it was trained for. If the real arm holds the
cylinder visibly higher or lower in the fingers than that, write down by how much.

## 6. Optional: camera pose

Unchanged from the first session (`docs/GEN3_LITE_REAL2SIM_SESSION.md`, step 5), and
only if the camera's position is final.

## Bring back

`runs/` and `*.log` are not tracked by git, so copy what is under `runs/` first.

1. `recordings/s2_*.npz`.
2. `runs/s2_r0_first/` and `runs/s2_r0_teacher/` (`steps.csv`, `episodes.csv`,
   `run_meta.json`), copied to `recordings/s2_r0_first/` and `recordings/s2_r0_teacher/`.
3. The table drop measured with the ruler, the cylinder's mass, the riser's thickness,
   the shelf's measured size.
4. Step 4's outcome per mark, and anything seen in step 5 that the success column does
   not say (where a failure happened: missed grasp, slipped, knocked over, placed and
   fell).
5. Anything that stopped a run: the message and the limit counters printed.
6. Any change made to the configurations for this bench.

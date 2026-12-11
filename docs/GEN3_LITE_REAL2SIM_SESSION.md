# Real-to-sim session on the Gen3 Lite: what to record and bring back

One session on the robot machine (Ubuntu 24.04, ROS 2 Jazzy). No learned policy runs.
The session measures how the real controller and gripper respond, so the simulators can
be set to match. Why: `docs/GEN3_LITE_SIM2REAL.md`, gates G3, G6 and G7. Written
8 Dec 2026.

**Run on 9 Dec 2026: results in `docs/GEN3_LITE_REAL2SIM_RESULTS.md`.** On that day two
commands below did not work as written: the move from home to the reset pose is blocked by
the workspace guard. Since 10 Dec 2026 `config/sim2real/t1_sysid.json` turns
`home_on_connect` off and names the intermediate pose (`reset_via`), the recorder checks
its route against the guard before it moves, and it returns to the reset pose when a
recording ends, so the commands below work as written and the `--robot.home_on_connect=false`
in step 2 is no longer needed. The next session is `docs/GEN3_LITE_ARM_SESSION_2.md`.

**The operator runs every command that moves the arm, with a hand on the emergency
stop.** Every command below that has `--run.confirm_motion=true` moves the arm.

## Before the arm moves

```bash
git fetch && git checkout sim2real_gen3_lite
. gen3_lite_env.sh
pip install -e . --no-deps            # pyproject.toml gained two packages
python -m pytest tests/test_sim2real_sysid.py -q -k "compose or config or failing"   # no hardware, seconds
```

Then the whole recorder once on the fake arm (nothing moves), to check the install:

```bash
python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json \
    --robot.type=gen3_lite_hil_fake --robot.urdf_path=tests/fixtures/gen3_lite.urdf \
    --rehearse=measured,linear,0.03,5,0.8 --out=/tmp/rehearsal.npz
python -m sim2real_gen3_lite.sysid.fit /tmp/rehearsal.npz --urdf tests/fixtures/gen3_lite.urdf
```

The fit should print "segments start from the measured state", "linear", a gripper
speed near 0.6 and `PASS`.

`config/sim2real/t1_sysid.json` holds the reset pose, the tool box (x 0.24 to 0.40,
y 0.04 to 0.28, z 0.05 to 0.27, base frame) and `use_gripper`. It has no no-go boxes
and the default table plane. If the workspace setup from the handoff
(`docs/GEN3_LITE_HILSERL_HANDOFF.md`, step 3) gave different values for this bench,
put them in this file before recording, and say so in the hand-back.

## 0. Bring-up (gate G0)

If `gen3_lite_hil` has not yet run on this arm, do steps 0, 2 and 3 of
`docs/GEN3_LITE_HILSERL_HANDOFF.md` first. Write down:

- which controller yaml the driver was launched with (stock, or
  `config/gen3_lite_ros2_controllers_streaming.yaml`);
- `ros2 topic hz /joint_states` (the recorder also reports the rate it sees and
  whether velocities are present);
- machine facts: OS, ROS distro, GPU and driver, RAM, torch version, kortex commit.

## 1. Arm and empty gripper (gate G3), twice per controller yaml

Workspace empty. Fingers clear: after the arm moves, the gripper closes and opens twice.
About 50 s each.

```bash
python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json \
    --out=recordings/sysid_stock_a.npz --note="stock controller yaml" --run.confirm_motion=true
python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json --seed=1 \
    --out=recordings/sysid_stock_b.npz --note="stock controller yaml" --run.confirm_motion=true
```

The arm goes to its home pose and then to the reset pose (tool at about x 0.30, y 0.15,
z 0.20, pointing down), then makes small moves within 5 cm of it, upward first. If the streaming yaml is a
candidate, restart the driver with it and record `sysid_streaming_a/b.npz` with that
note. Do not turn on `stream_velocities`: the fit refuses such recordings.

Fit before going on:

```bash
python -m sim2real_gen3_lite.sysid.fit recordings/sysid_stock_a.npz recordings/sysid_stock_b.npz \
    --urdf tests/fixtures/gen3_lite.urdf --out config/sim2real/sysid_stock.json
```

Good: the held-out line says `PASS` (95th percentile tool error under 5 mm), four or
more joints are "excited", and the recorder printed no `NOTE: a limit acted`. If it
did print that note, the tool box is tighter than the plan here; fix the box or lower
`--reach_cm` and record again.

## 2. Gripper closed on the cylinder (gate G7, first part)

Needs the T1 cylinder: 6 cm across, 10 cm tall, about 85 g. Another rigid 6 cm cylinder
will do; note what it was.

After step 1 the arm rests at the reset pose, the driver holding it. Mark the table
directly under the gripper (x 0.30, y 0.15 in the base frame) and stand the cylinder on
the mark. The open fingers leave about 2 cm each side.

By default the robot class drives to Kinova's home pose on every connect and the
recorder then returns to the reset pose, which here would carry the arm away and back
over the standing cylinder. The arm is already at the reset pose, so this command turns
that first move off (`--robot.home_on_connect=false`); the recorder's own guarded move
to the reset pose still runs and has nowhere to go. If the arm has been moved since
step 1, leave the cylinder off the table, run step 1's first command again, and then
place it.

```bash
python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json \
    --robot.home_on_connect=false --arm_plan=false --descend_cm=12.5 --gripper_cycles=3 \
    --out=recordings/gripper_on_cylinder_a.npz --note="T1 cylinder, stock yaml" --run.confirm_motion=true
```

The gripper comes straight down 12.5 cm with the fingers open (tool to z 0.075, the
fingertips level with the middle of the cylinder), closes on the cylinder and opens
three times, and rises. The recorder keeps sending "down" until the robot class has
applied the full distance, and prints how far the tool went. Watch the first descent:
stop it if a finger is going to land on the cylinder. Record it twice (`_a`, `_b`), turning the
cylinder a little between them.

## 3. Replay of simulated teacher motions (gate G7, second part)

Workspace EMPTY: no cylinder, no shelf. Each file is one simulated pick and place,
about 5 s, driven open loop: down to z 0.06 near the table, gripper closes on nothing,
up, across to where the shelf would be, down, open. The robot's tool box and guard
still apply.

```bash
for i in 0 1 2 3 4; do
  python -m sim2real_gen3_lite.sysid.record --config_path=config/sim2real/t1_sysid.json \
      --plan_file=config/sim2real/replay/t1_teacher_$i.npz \
      --out=recordings/replay_$i.npz --note="stock controller yaml" --run.confirm_motion=true
done
```

## 4. Fit everything

```bash
python -m sim2real_gen3_lite.sysid.fit recordings/sysid_stock_a.npz recordings/sysid_stock_b.npz \
    --gripper recordings/gripper_on_cylinder_*.npz --validate recordings/replay_*.npz \
    --urdf tests/fixtures/gen3_lite.urdf --out config/sim2real/sysid_stock.json
```

What the output answers:

| Line | Question it settles |
| --- | --- |
| `Chosen: segments start from ...` | which controller model the simulators should use, and how clearly |
| `lag on a ramp ms` | how far the arm trails its commands (Gazebo suggested 2 cm at 0.1 m/s) |
| `Held-out tool error` | whether the model is good enough (gate: 95th percentile under 5 mm) |
| `Gripper: closes at ...` | which simulator's gripper is closer: 0.40 (mjlab), about 0.6 (Gazebo), about 2 (Genesis) |
| `reading at [...] s after a close command` | the shape of the response: constant rate, or a jump that slows |
| `reading closed on the object` | 0.45 (mjlab) or 0.48 (Genesis) |
| `Validation on replay_*` | whether a model fitted on small moves predicts policy-like motion across the tool box |

A `FAIL` on validation with a `PASS` on the held-out line is a result, not a broken
session: it means the model needs more than small moves near the reset pose.

## 5. Optional: camera pose

Only if the head-on camera's position is final. Print the board
(`python -m sim2real_gen3_lite.calib.camera_pose --print-board board.png`), fix it flat
in view, save one image, touch four or more of its corners with the tool tip and note
the tool position at each. `docs/GEN3_LITE_SIM2REAL.md`, section 5, has the solve.

## Bring back

1. `recordings/*.npz` and `config/sim2real/sysid_*.json`. They are small: commit them on
   the branch, or copy the two folders.
2. The G0 facts: controller yaml, `/joint_states` rate, velocities or not, machine facts.
3. Any change made to `config/sim2real/t1_sysid.json` for this bench.
4. Anything that stopped a run: the message, and the limit counters the recorder printed.
5. Anything suggesting the default limits are wrong for this arm. Flag it; do not change
   them.

## Not for this session

- Any learned policy on the arm. None is cleared: see gate G6 in
  `docs/GEN3_LITE_SIM2REAL.md`.
- The 20-grasp grid of G7. It follows once the simulated gripper matches these
  recordings.

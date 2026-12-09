Robot-side configurations for the sim-to-real runs (see `docs/GEN3_LITE_SIM2REAL.md`).

| File | For |
| --- | --- |
| `t1_fake.json` | `policy_runner` on the fake arm: checks an export end to end with no hardware |
| `t1_genesis.json` | gate G6: the state teacher through the real `Gen3LiteHil` class in the Genesis scene, object start spread over T1's start region, success from the simulator's state. Needs the `lerobot-ros-genesis` environment |
| `t1_sysid.json` | the system-identification recorder on the real arm (`sim2real_gen3_lite.sysid.record --config_path=...`): T1's reset pose and floor, gripper on, and 3 cm more headroom than T1's tool box so the excitation moves are not clipped. Add the lab's no-go boxes and table plane from the workspace setup |
| `replay/t1_teacher_*.npz` | five action sequences from a simulated teacher (run 4, iteration 300), for the recorder's `--plan_file` in an empty workspace; made by `mjlab_gen3_lite.export_replay` |
| `t1_real_teacher.json` | arm R0 on the real arm: the state teacher with the object on measured marks. The operator runs it |

The robot block of each must equal `sim2real_gen3_lite/t1_task.py` (tool box, reset pose,
gripper in use); a test checks this, and `policy_runner` refuses to start if the live
configuration differs from the policy's contract. System-identification results
(`sysid_*.json`) and camera poses (`camera_*.json`) are written here by the tools once
there are recordings.

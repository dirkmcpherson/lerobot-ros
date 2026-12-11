Robot-side configurations for the sim-to-real runs (see `docs/GEN3_LITE_SIM2REAL.md`).

| File | For |
| --- | --- |
| `t1_fake.json` | `policy_runner` on the fake arm: checks an export end to end with no hardware |
| `t1_genesis.json` | gate G6: the state teacher through the real `Gen3LiteHil` class in the Genesis scene, object start spread over T1's start region, success from the simulator's state. Needs the `lerobot-ros-genesis` environment |
| `t1_sysid.json` | the system-identification recorder on the real arm (`sim2real_gen3_lite.sysid.record --config_path=...`): T1's reset pose and floor, gripper on, and 3 cm more headroom than T1's tool box so the excitation moves are not clipped. Add the lab's no-go boxes and table plane from the workspace setup |
| `sysid_stock.json`, `sysid_streaming.json` | the controller model fitted to the recordings of 9 Dec 2026 under each controller yaml (`sysid.fit --out`). The streaming one passes gate G3 |
| `policies/teacher_t1_run6/` | the state teacher for the arm: `policy.pt` and `contract.json`, run 6 at iteration 300, trained in the scene calibrated to the recordings of 9 Dec 2026 and for the streaming controller yaml. Results: `docs/GEN3_LITE_SIM2REAL.md`, gate G4 |
| `replay/t1_run6_mark*.npz` | one simulated pick and place of that teacher from each of the start marks 0, 3, 16, 19 and 9, for the recorder's `--plan_file`: in an empty workspace, then with the cylinder on that mark and the shelf in place (`docs/GEN3_LITE_ARM_SESSION_2.md`); made by `mjlab_gen3_lite.evaluate --marks ... --dump` and `export_replay` |
| `replay/t1_teacher_*.npz` | the five sequences replayed on the arm on 9 Dec 2026, from a teacher trained before calibration (run 4, iteration 300) |
| `t1_real_teacher.json` | arm R0 on the real arm: the state teacher with the object on marks set by the arm (`sim2real_gen3_lite.marks`, same file). `runner.marks` picks the grid marks the 20 episodes cycle through: the four corners and the middle, because the outlines of neighbouring marks overlap. The operator runs both |

The robot block of each must equal `sim2real_gen3_lite/t1_task.py` (tool box, reset pose,
gripper in use); a test checks this, and `policy_runner` refuses to start if the live
configuration differs from the policy's contract. The two real-arm files turn
`home_on_connect` off and name `reset_via`, the pose to go through when the guard blocks
the straight joint path to the reset pose (it does from Kinova's home pose); a test runs
both through the mesh guard. System-identification results
(`sysid_*.json`) and camera poses (`camera_*.json`) are written here by the tools once
there are recordings.

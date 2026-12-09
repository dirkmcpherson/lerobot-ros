"""Export a trained T1 teacher as what the robot side runs: a TorchScript policy and its
contract (``sim2real_gen3_lite.contract``).

    python -m mjlab_gen3_lite.export --checkpoint runs/sim2real/gen3_lite_t1_teacher/<run>/model_799.pt \
        --out exports/teacher_t1

The exported module takes the contract's inputs ({"state": (1, 14), "privileged":
(1, 6)}) and returns (1, 4): x, y, z clipped to [-1, 1] and the gripper code (0 close,
1 stay, 2 open). ``--untrained`` exports a freshly initialised network, to test the
plumbing on the robot side without a training run.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from sim2real_gen3_lite.contract import Contract, ObservationSpec, SimulatedArm, command_path_dict, file_sha256, kinematics_signature

from . import assets, t1, tasks

PRIVILEGED_KEYS = ["object_minus_tool.x", "object_minus_tool.y", "object_minus_tool.z", "shelf_top.x", "shelf_top.y", "shelf_top.z"]


class ContractPolicy(torch.nn.Module):
    def __init__(self, actor: torch.nn.Module, gripper_threshold: float):
        super().__init__()
        self.actor = actor
        self.threshold = gripper_threshold

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        a = self.actor(torch.cat([obs["state"], obs["privileged"]], dim=-1))
        g = a[:, 3]
        code = torch.ones_like(g)
        code = torch.where(g < -self.threshold, torch.zeros_like(g), code)
        code = torch.where(g > self.threshold, torch.full_like(g, 2.0), code)
        return torch.cat([a[:, :3].clamp(-1.0, 1.0), code.unsqueeze(-1)], dim=-1)


def evaluation_grid(opt: t1.T1Options, nx: int = 5, ny: int = 4) -> list[list[float]]:
    xs = torch.linspace(opt.start_x[0], opt.start_x[1], nx).tolist()
    ys = torch.linspace(opt.start_y[0], opt.start_y[1], ny).tolist()
    return [[round(x, 4), round(y, 4), assets.OBJECT_HEIGHT / 2] for x in xs for y in ys]


def export(checkpoint: str | None, out: str, device: str = "cuda:0") -> Path:
    opt = t1.T1Options(num_envs=1)
    env_cfg = t1.t1_env_cfg(opt)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(env_cfg, device=device))
    agent_cfg = tasks.teacher_ppo_cfg()
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
    if checkpoint:
        runner.load(checkpoint)
    actor = runner.alg.actor
    actor = getattr(actor, "_orig_mod", actor)  # a compiled model wraps the real one
    action_cfg = env_cfg.actions["ee_delta"]
    policy = ContractPolicy(actor.as_jit(), action_cfg.gripper_threshold).to("cpu").eval()

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(policy)
    example = {"state": torch.zeros(1, 14), "privileged": torch.zeros(1, 6)}
    assert scripted(example).shape == (1, 4)
    scripted.save(str(out_dir / "policy.pt"))

    command = action_cfg.command
    top = [assets.SHELF_POSITION[0], assets.SHELF_POSITION[1], assets.SHELF_POSITION[2] + assets.SHELF_SIZE[2] / 2]
    contract = Contract(
        task="T1_cylinder_to_shelf", control_period_s=t1.CONTROL_PERIOD,
        observation=ObservationSpec(cameras={}, image_history=1, previous_action=True, privileged_keys=list(PRIVILEGED_KEYS)),
        command_path=command_path_dict(command),
        kinematics_signature=kinematics_signature(command.urdf_path, command.joint_names, command.ee_link),
        simulated_arm=SimulatedArm(
            trajectory_start=opt.trajectory_start, trajectory_interpolation=opt.trajectory_interpolation,
            action_time_s=action_cfg.trajectory.action_time_s, actuator_delay_s=list(action_cfg.delay_range_s),
            actuator_natural_freq_hz=[0.0, 0.0], actuator_damping_ratio=[0.0, 0.0],
            simulator="mjlab / MuJoCo Warp, restock gains (not yet system-identified)"),
        start_region={"x": list(opt.start_x), "y": list(opt.start_y), "object_radius": assets.OBJECT_RADIUS,
                      "object_height": assets.OBJECT_HEIGHT, "object_mass": assets.OBJECT_MASS,
                      "shelf_position": list(assets.SHELF_POSITION), "shelf_size": list(assets.SHELF_SIZE), "shelf_top": top},
        evaluation_grid=evaluation_grid(opt), episode_s=opt.episode_s, policy_file="policy.pt",
        policy_sha256=file_sha256(out_dir / "policy.pt"),
        notes=("teacher, privileged state; " + (f"checkpoint {Path(checkpoint).name}" if checkpoint else "UNTRAINED network (plumbing test)")),
    )
    contract.save(out_dir / "contract.json")
    env.close()
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if not args.checkpoint and not args.untrained:
        ap.error("give --checkpoint, or --untrained for a plumbing test")
    print(f"Wrote {export(args.checkpoint, args.out, args.device)}")


if __name__ == "__main__":
    main()

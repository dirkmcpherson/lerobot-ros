"""Gate G1b, second part: does the cylinder stand still where it is put?

    python -m mjlab_gen3_lite.check_rest

Sets the cylinder down on the table and on the shelf (arm parked, no contact with it),
gives it a small sideways knock, and reports its speed and tilt over the following
seconds, for the primitive cylinder and for the prism mesh, at both physics steps.
"""

import json

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import sample_uniform

from . import assets, t1


def run(shape: str, physics_dt: float, where: str, num_envs: int = 64, seconds: float = 4.0, device: str = "cuda:0") -> dict:
    cfg = t1.t1_env_cfg(t1.T1Options(num_envs=num_envs, physics_dt=physics_dt, episode_s=60.0, object_shape=shape))
    cfg.seed = 0
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    obj = env.scene["object"]
    pose = torch.zeros(num_envs, 7, device=device)
    pose[:, 3] = 1.0
    if where == "shelf":
        top = t1.shelf_top_center(env)
        pose[:, :2] = top[:, :2] + sample_uniform(-0.02, 0.02, (num_envs, 2), device)
        pose[:, 2] = top[:, 2] + assets.OBJECT_HEIGHT / 2 + 0.001
    else:
        pose[:, 0] = sample_uniform(0.26, 0.38, (num_envs,), device)
        pose[:, 1] = sample_uniform(0.06, 0.14, (num_envs,), device)
        pose[:, 2] = assets.OBJECT_HEIGHT / 2 + 0.001
    obj.write_root_link_pose_to_sim(pose)
    knock = torch.zeros(num_envs, 6, device=device)
    knock[:, :2] = sample_uniform(-0.03, 0.03, (num_envs, 2), device)  # up to 3 cm/s sideways
    obj.write_root_link_velocity_to_sim(knock)
    zero = torch.zeros(num_envs, 4, device=device)
    steps = int(seconds / t1.CONTROL_PERIOD)
    speeds, tilts = [], []
    for k in range(steps):
        env.step(zero)
        if k >= steps // 2:  # after it has had two seconds to settle
            speeds.append(obj.data.root_link_lin_vel_w.norm(dim=-1))
            tilts.append(torch.rad2deg(torch.acos(t1.object_upright(env).clamp(-1, 1))))
    speed, tilt = torch.stack(speeds), torch.stack(tilts)
    drift = (obj.data.root_link_pos_w[:, :2] - pose[:, :2]).norm(dim=-1)
    result = {"shape": shape, "physics_dt": physics_dt, "where": where,
              "speed_mm_s_median": round(float(speed.median()) * 1000, 2), "speed_mm_s_max": round(float(speed.max()) * 1000, 2),
              "tilt_deg_max": round(float(tilt.max()), 3), "drift_mm_max": round(float(drift.max()) * 1000, 2),
              "standing": float((t1.object_upright(env) > 0.95).float().mean())}
    env.close()
    return result


def main() -> None:
    for shape in ("cylinder", "prism"):
        for dt in (0.0025, 0.00125):
            for where in ("table", "shelf"):
                print(json.dumps(run(shape, dt, where)), flush=True)


if __name__ == "__main__":
    main()

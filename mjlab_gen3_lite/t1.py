"""T1: pick a standing cylinder and place it on a low shelf (the repo's Genesis task),
in mjlab, driven through the real arm's command path.

World frame = robot base frame; the table top is the plane z = 0. Top-down grasp, tool
orientation frozen at the reset pose, action = (x, y, z, gripper).
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp import terminations as base_terminations
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import random_yaw_orientation, sample_uniform
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from sim2real_gen3_lite import t1_task
from sim2real_gen3_lite.control_model import GRIPPER_STAY, CommandPathConfig, TrajectoryConfig
from sim2real_gen3_lite.t1_task import CONTROL_PERIOD, TOP_DOWN

from . import assets
from .actions import EeDeltaAction, EeDeltaActionCfg
from .bank import FAMILIES, Bank, BankConfig

URDF = str(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "gen3_lite.urdf")


RESET_STATES_FILE = Path(__file__).parent / "t1_reset_states.npz"


@dataclass
class T1Options:
    num_envs: int = 1024
    physics_dt: float = assets.PHYSICS_DT
    episode_s: float = t1_task.EPISODE_S
    # Object start region on the table (centre of the cylinder), clear of the shelf.
    start_x: tuple[float, float] = t1_task.START_X
    start_y: tuple[float, float] = t1_task.START_Y
    # Arm start: the reset pose, plus this much uniform joint noise (rad).
    arm_noise: float = 0.0
    trajectory_start: str = "desired"
    trajectory_interpolation: str = "linear"
    delay_range_s: tuple[float, float] = (0.0, 0.0)
    period_jitter_s: float = 0.0
    observation_noise: bool = False
    # "prism" (a convex mesh, stable on the GPU) or "cylinder" (the primitive); see assets.object_spec.
    object_shape: str = "prism"
    # Training only: this share of episodes starts from a recorded state in which the
    # gripper already holds the cylinder (lifted, in transit, or set down on the shelf),
    # from the file written by ``mjlab_gen3_lite.reset_states``. Zero: every episode
    # starts with the cylinder on the table, as an evaluation must.
    reset_state_fraction: float = 0.0
    # The ranges below are drawn per episode around the calibration in assets.py, which
    # is the real arm as recorded on 9 Dec 2026. (1.0, 1.0) and the defaults: exactly that.
    #
    # Arm speed: every arm joint's damping, which sets its lag behind a moving command
    # (20 to 32 ms as calibrated), times one factor drawn log-uniformly.
    arm_damping_scale: tuple[float, float] = (1.0, 1.0)
    # Each joint settles this far (rad, +-) from its command; the real arm: up to 0.1 degree.
    command_bias_rad: float = 0.0
    # Gripper speed: the fingers close at their force limit over their damping (1.5
    # driver units/s as calibrated), so a factor of 0.75 is a third faster. A teacher
    # trained at one speed timed its close to it and failed at another (gate G6).
    gripper_damping_scale: tuple[float, float] = (1.0, 1.0)
    # What the driver reports with the gripper open and closed on nothing (assets.gripper_reading).
    gripper_open_rest: tuple[float, float] = (assets.GRIPPER_OPEN_REST, assets.GRIPPER_OPEN_REST)
    gripper_closed_stop: tuple[float, float] = (assets.GRIPPER_CLOSED_STOP, assets.GRIPPER_CLOSED_STOP)
    # The cylinder's mass (it has not been weighed) and the finger pads' friction, as factors.
    object_mass_scale: tuple[float, float] = (1.0, 1.0)
    finger_friction_scale: tuple[float, float] = (1.0, 1.0)
    # The teacher is told the object is this far (m, x and y, +-) from where it is, the
    # same all episode: on the real arm the object is put on a mark by hand.
    object_position_bias_m: float = 0.0
    reset_states: str = str(RESET_STATES_FILE)
    # Training only, instead of reset_state_fraction: every episode starts from a state
    # of a fixed pool (bank.py), drawn uniformly or by Success Guided Sampling (sgs.py).
    bank: BankConfig | None = None


def command_config() -> CommandPathConfig:
    return t1_task.command_config(URDF)


# ---------------------------------------------------------------------- state shared by terms


def action_term(env: ManagerBasedRlEnv) -> EeDeltaAction:
    return env.action_manager.get_term("ee_delta")


def tool_position(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    return robot.data.site_pos_w[:, robot.find_sites("tool_frame")[0][0]]


def finger_center(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    ids = robot.find_sites(("right_fingertip", "left_fingertip"))[0]
    return robot.data.site_pos_w[:, ids].mean(dim=1)


def object_position(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.scene["object"].data.root_link_pos_w


def object_upright(env: ManagerBasedRlEnv) -> torch.Tensor:
    """z component of the cylinder's axis: 1 standing, 0 on its side."""
    return -env.scene["object"].data.projected_gravity_b[:, 2]


def shelf_top_center(env: ManagerBasedRlEnv) -> torch.Tensor:
    p = torch.tensor(assets.SHELF_POSITION, device=env.device)
    return (p + torch.tensor([0.0, 0.0, assets.SHELF_SIZE[2] / 2], device=env.device)).expand(env.num_envs, 3)


def on_shelf(env: ManagerBasedRlEnv, margin: float = 0.015) -> torch.Tensor:
    """The cylinder stands on the shelf: centre over the shelf top (inset by ``margin``),
    at resting height, upright, nearly still."""
    obj, top = object_position(env), shelf_top_center(env)
    half = torch.tensor([assets.SHELF_SIZE[0] / 2 - margin, assets.SHELF_SIZE[1] / 2 - margin], device=env.device)
    over = ((obj[:, :2] - top[:, :2]).abs() < half).all(dim=-1)
    resting = (obj[:, 2] - (top[:, 2] + assets.OBJECT_HEIGHT / 2)).abs() < 0.008
    still = env.scene["object"].data.root_link_lin_vel_w.norm(dim=-1) < 0.05
    return over & resting & (object_upright(env) > 0.95) & still


def success(env: ManagerBasedRlEnv) -> torch.Tensor:
    """On the shelf with the gripper open and clear of the cylinder."""
    released = action_term(env).gripper_position() < 0.2
    clear = (finger_center(env)[:, 2] - object_position(env)[:, 2]) > 0.03
    return on_shelf(env) & released & clear


# ---------------------------------------------------------------------- observations


def obs_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The contract's state vector: joints, gripper, tool position, then the previous
    applied action and gripper command."""
    term = action_term(env)
    return torch.cat([term.arm_joints(), term.gripper_position().unsqueeze(-1), tool_position(env),
                      term.applied_action(), term.gripper_code.unsqueeze(-1)], dim=-1)


def obs_privileged(env: ManagerBasedRlEnv) -> torch.Tensor:
    """What only the teacher gets: the object relative to the tool, and the shelf. The
    object's position carries the episode's placement error (zero unless randomized)."""
    told = object_position(env) + action_term(env).object_bias
    return torch.cat([told - tool_position(env), shelf_top_center(env)], dim=-1)


def obs_critic_extra(env: ManagerBasedRlEnv) -> torch.Tensor:
    obj = env.scene["object"].data
    return torch.cat([obj.root_link_lin_vel_w, object_upright(env).unsqueeze(-1), finger_center(env) - object_position(env),
                      on_shelf(env).float().unsqueeze(-1)], dim=-1)


def step_with(env: ManagerBasedRlEnv, policy, privileged: torch.Tensor | None = None, policy_device: str | None = None) -> torch.Tensor:
    """One control step under a contract policy (``export.contract_policy`` or a shipped
    policy file). It is shown the state and, in place of the truth if given,
    ``privileged``. Returns its output: x, y, z and the gripper code (0 close, 1 stay,
    2 open), which the action term takes as -1, 0, +1."""
    obs = {"state": obs_state(env), "privileged": obs_privileged(env) if privileged is None else privileged}
    if policy_device is not None:
        obs = {k: v.to(policy_device) for k, v in obs.items()}
    out = policy(obs).to(env.device)
    env.step(torch.cat([out[:, :3], out[:, 3:4] - float(GRIPPER_STAY)], dim=-1))
    return out


# ---------------------------------------------------------------------- rewards


def reward_reach(env: ManagerBasedRlEnv, std: float = 0.08) -> torch.Tensor:
    d = (finger_center(env) - object_position(env)).norm(dim=-1)
    return torch.exp(-((d / std) ** 2)) * (~on_shelf(env)).float()


def lifted(env: ManagerBasedRlEnv) -> torch.Tensor:
    """0..1: how far the cylinder is off the table, counted only while between the fingers."""
    held = (finger_center(env) - object_position(env)).norm(dim=-1) < 0.04
    height = (object_position(env)[:, 2] - assets.OBJECT_HEIGHT / 2).clamp(0.0, 0.06) / 0.06
    return height * held.float()


def reward_lift(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Not paid once the cylinder stands on the shelf: holding it there must not beat letting go."""
    return lifted(env) * (~on_shelf(env)).float()


def reward_carry(env: ManagerBasedRlEnv, std: float = 0.08) -> torch.Tensor:
    target = shelf_top_center(env) + torch.tensor([0.0, 0.0, assets.OBJECT_HEIGHT / 2], device=env.device)
    d = (object_position(env) - target).norm(dim=-1)
    return lifted(env) * torch.exp(-((d / std) ** 2)) * (~on_shelf(env)).float()


def reward_on_shelf(env: ManagerBasedRlEnv) -> torch.Tensor:
    return on_shelf(env).float()


def reward_release(env: ManagerBasedRlEnv) -> torch.Tensor:
    """On the shelf: the gripper is being asked to open, then the open fingers clear the cylinder.

    The first part pays on the command, on the step it is given. Paying on how far the
    fingers have opened did not work: a one-step "open" during exploration moved them
    too little to outweigh the toggle penalty, and the policy learned to hold on.
    """
    term = action_term(env)
    cmd = term.cfg.command
    middle = 0.5 * (cmd.gripper_open_position + cmd.gripper_close_position)
    asked_open = (term.gripper_command < middle).float()
    released = (term.gripper_position() < 0.2).float()
    clear = ((finger_center(env)[:, 2] - object_position(env)[:, 2]) / 0.05).clamp(0.0, 1.0)
    return on_shelf(env).float() * (asked_open + released * clear)


def reward_success(env: ManagerBasedRlEnv) -> torch.Tensor:
    return success(env).float()


def penalty_leaning(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The command path refused or cut the step (tool box wall, IK rejection, guard)."""
    last = action_term(env).last
    return torch.zeros(env.num_envs, device=env.device) if last is None else last.leaning().float()


def penalty_gripper_toggle(env: ManagerBasedRlEnv) -> torch.Tensor:
    last = action_term(env).last
    return torch.zeros(env.num_envs, device=env.device) if last is None else last.gripper_toggled.float()


def penalty_action_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
    a = env.action_manager
    return torch.sum(torch.square(a.action[:, :3] - a.prev_action[:, :3]), dim=-1)


def penalty_tipped(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (object_upright(env) < 0.7).float()


# ---------------------------------------------------------------------- terminations, events


def object_lost(env: ManagerBasedRlEnv) -> torch.Tensor:
    p = object_position(env)
    return (p[:, 2] < -0.02) | (p[:, 0] < 0.10) | (p[:, 0] > 0.60) | (p[:, 1] < -0.15) | (p[:, 1] > 0.45)


def state_joint_ids(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The arm's joints, then the fingers': the order of the joints in a recorded state."""
    found = env.scene["robot"].find_joints((*assets.ARM_JOINTS, *assets.FINGER_JOINTS), preserve_order=True)[0]
    return torch.tensor(found, device=env.device)


def write_joints(env: ManagerBasedRlEnv, env_ids: torch.Tensor, joints: torch.Tensor) -> None:
    """These environments' arm and fingers at ``joints``, at rest, and held there."""
    robot, ids = env.scene["robot"], state_joint_ids(env)
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids, joint_ids=ids)
    robot.set_joint_position_target(joints, joint_ids=ids, env_ids=env_ids)


def write_object(env: ManagerBasedRlEnv, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
    """These environments' cylinder at ``pose`` (position, then quaternion w x y z), at rest."""
    obj = env.scene["object"]
    obj.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    obj.write_root_link_velocity_to_sim(torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids)


def reset_arm(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, noise: float = 0.0) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    arm = torch.tensor(TOP_DOWN, device=env.device) + sample_uniform(-noise, noise, (n, len(TOP_DOWN)), env.device)
    fingers = torch.tensor(assets.driver_to_model_gripper(0.0), device=env.device).expand(n, -1)
    write_joints(env, env_ids, torch.cat([arm, fingers], dim=-1))


def reset_object(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, x: tuple[float, float], y: tuple[float, float]) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    lo, hi = (torch.tensor(corner, device=env.device) for corner in zip(x, y, strict=True))
    height = torch.full((n, 1), assets.OBJECT_HEIGHT / 2 + 0.001, device=env.device)
    write_object(env, env_ids, torch.cat([sample_uniform(lo, hi, (n, 2), env.device), height, random_yaw_orientation(n, env.device)], dim=-1))


def reset_scene_signature() -> dict:
    """What a recorded state depends on: a file recorded in another scene is refused."""
    return {
        "shelf_position": list(assets.SHELF_POSITION), "shelf_size": list(assets.SHELF_SIZE),
        "object_radius": assets.OBJECT_RADIUS, "object_height": assets.OBJECT_HEIGHT,
        "joints": [*assets.ARM_JOINTS, *assets.FINGER_JOINTS],
    }


@functools.lru_cache(maxsize=4)
def load_reset_states(path: str, device: str) -> dict[str, torch.Tensor]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found; write it with: python -m mjlab_gen3_lite.reset_states --out {path}")
    with np.load(path, allow_pickle=False) as f:
        if json.loads(str(f["scene"])) != reset_scene_signature():
            raise ValueError(f"{path} was recorded in a different scene; record it again with mjlab_gen3_lite.reset_states")
        out = {k: torch.as_tensor(f[k], dtype=torch.float32, device=device) for k in ("joints", "object_pose")}
        on_shelf_flag = torch.as_tensor(f["on_shelf"], dtype=torch.bool, device=device)
    out["shelf_ids"], out["air_ids"] = on_shelf_flag.nonzero().squeeze(-1), (~on_shelf_flag).nonzero().squeeze(-1)
    if len(out["shelf_ids"]) == 0 or len(out["air_ids"]) == 0:
        raise ValueError(f"{path} needs both held-in-the-air and held-on-the-shelf states")
    return out


def reset_from_states(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, path: str, fraction: float, on_shelf_share: float = 0.5) -> None:
    """After the normal reset: move ``fraction`` of the environments to a recorded state
    in which the gripper holds the cylinder, ``on_shelf_share`` of them set down on the shelf."""
    env_ids = resolve_env_ids(env, env_ids)
    term = action_term(env)
    term.start_closed(env_ids, False)
    chosen = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
    n = len(chosen)
    if n == 0:
        return
    states = load_reset_states(path, str(env.device))
    shelf, air = states["shelf_ids"], states["air_ids"]
    pick = torch.where(
        torch.rand(n, device=env.device) < on_shelf_share,
        shelf[torch.randint(len(shelf), (n,), device=env.device)],
        air[torch.randint(len(air), (n,), device=env.device)],
    )
    write_joints(env, chosen, states["joints"][pick])
    write_object(env, chosen, states["object_pose"][pick])
    term.start_closed(chosen)


def bank_of(env: ManagerBasedRlEnv, cfg: BankConfig) -> Bank:
    """The environment's reset bank, made on first use."""
    found = getattr(env, "reset_bank", None)
    if found is None:
        found = env.reset_bank = Bank(cfg, env.num_envs, str(env.device), reset_scene_signature())
        # The step count at which each environment's current episode was started from the pool.
        env.reset_bank_step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    return found


def bank_outcomes(env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice, cfg: BankConfig) -> dict[str, float]:
    """Curriculum term. mjlab calls it for the environments whose episode has just ended,
    on their final state and before anything is reset: each outcome goes to the pool
    state that episode started from. What it returns is logged as Curriculum/bank/..."""
    bank = bank_of(env, cfg)
    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    if (bank.assigned[ids] >= 0).any():
        # rsl_rl starts training with every environment's clock at a random time, so
        # that they do not all end together: those first episodes get less than their
        # time, and their clock reads more steps than were taken. They are left out.
        whole = env.episode_length_buf[ids] == env.common_step_counter - env.reset_bank_step[ids]
        bank.finish(ids, success(env)[ids], whole)
    return bank.stats()


def reset_from_bank(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, cfg: BankConfig, arm_noise: float = 0.0) -> None:
    """Reset event, after the plain reset: every one of these environments starts from a
    state drawn from the pool. ``arm_noise`` is added to the "start" family only; the
    other states were checked as they are."""
    env_ids = resolve_env_ids(env, env_ids)
    bank = bank_of(env, cfg)
    state = bank.draw(env_ids)
    env.reset_bank_step[env_ids] = env.common_step_counter
    joints = bank.joints[state].clone()
    plain = (bank.family[state] == FAMILIES.index("start")).unsqueeze(-1)
    arm = len(assets.ARM_JOINTS)
    joints[:, :arm] += plain * sample_uniform(-arm_noise, arm_noise, (len(env_ids), arm), env.device)
    write_joints(env, env_ids, joints)
    write_object(env, env_ids, bank.object_pose[state])
    term = action_term(env)
    term.start_closed(env_ids, False)
    term.start_closed(env_ids[bank.closed[state]])


# ---------------------------------------------------------------------- the configuration


def t1_env_cfg(opt: T1Options | None = None) -> ManagerBasedRlEnvCfg:
    opt = opt or T1Options()
    if opt.bank is not None and opt.reset_state_fraction > 0:
        raise ValueError("bank and reset_state_fraction are two ways to start episodes: set one")
    decimation = round(CONTROL_PERIOD / opt.physics_dt)
    fingers = dict(zip(assets.FINGER_JOINTS, assets.driver_to_model_gripper(0.0), strict=True))
    robot = EntityCfg(
        spec_fn=assets.robot_spec,
        init_state=EntityCfg.InitialStateCfg(joint_pos={**dict(zip(assets.ARM_JOINTS, TOP_DOWN, strict=True)), **fingers}),
        articulation=EntityArticulationInfoCfg(actuators=(XmlActuatorCfg(target_names_expr=(*assets.ARM_JOINTS, *assets.FINGER_JOINTS)),)),
    )
    obj = EntityCfg(spec_fn=functools.partial(assets.object_spec, opt.object_shape),
                    init_state=EntityCfg.InitialStateCfg(pos=(0.32, 0.08, assets.OBJECT_HEIGHT / 2 + 0.001)))
    shelf = EntityCfg(spec_fn=assets.shelf_spec, init_state=EntityCfg.InitialStateCfg(pos=assets.SHELF_POSITION))

    noise = (lambda a: Unoise(n_min=-a, n_max=a)) if opt.observation_noise else (lambda a: None)
    actor = {
        "state": ObservationTermCfg(func=obs_state, noise=noise(0.002)),
        "privileged": ObservationTermCfg(func=obs_privileged, noise=noise(0.003)),
    }
    critic = {**actor, "extra": ObservationTermCfg(func=obs_critic_extra)}

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(num_envs=opt.num_envs, env_spacing=0.0, terrain=TerrainEntityCfg(terrain_type="plane"),
                       entities={"robot": robot, "object": obj, "shelf": shelf}),
        observations={"actor": ObservationGroupCfg(actor, enable_corruption=opt.observation_noise),
                      "critic": ObservationGroupCfg(critic, enable_corruption=False)},
        actions={"ee_delta": EeDeltaActionCfg(
            entity_name="robot", command=command_config(),
            trajectory=TrajectoryConfig(0.2, opt.trajectory_start, opt.trajectory_interpolation),
            delay_range_s=opt.delay_range_s, period_jitter_s=opt.period_jitter_s, command_bias_rad=opt.command_bias_rad,
            gripper_open_rest=tuple(opt.gripper_open_rest), gripper_closed_stop=tuple(opt.gripper_closed_stop),
            object_position_bias_m=opt.object_position_bias_m)},
        events={
            "reset_arm": EventTermCfg(func=reset_arm, mode="reset", params={"noise": opt.arm_noise}),
            "reset_object": EventTermCfg(func=reset_object, mode="reset", params={"x": opt.start_x, "y": opt.start_y}),
            **({"gripper_speed": EventTermCfg(func=dr.joint_damping, mode="reset", params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=assets.FINGER_JOINTS), "operation": "scale",
                "distribution": "log_uniform", "ranges": opt.gripper_damping_scale, "shared_random": True})}
               if tuple(opt.gripper_damping_scale) != (1.0, 1.0) else {}),
            **({"arm_speed": EventTermCfg(func=dr.joint_damping, mode="reset", params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=assets.ARM_JOINTS), "operation": "scale",
                "distribution": "log_uniform", "ranges": opt.arm_damping_scale, "shared_random": True})}
               if tuple(opt.arm_damping_scale) != (1.0, 1.0) else {}),
            # Mass and friction are drawn once per environment, at startup: changing them
            # makes the simulator recompute its constants, which at every reset doubled
            # the training time. pseudo_inertia scales mass and inertia together by exp(2 alpha).
            **({"object_mass": EventTermCfg(func=dr.pseudo_inertia, mode="startup", params={
                "asset_cfg": SceneEntityCfg("object"),
                "alpha_range": tuple(0.5 * math.log(v) for v in opt.object_mass_scale)})}
               if tuple(opt.object_mass_scale) != (1.0, 1.0) else {}),
            **({"finger_friction": EventTermCfg(func=dr.geom_friction, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(".*finger.*",)), "operation": "scale",
                "distribution": "log_uniform", "ranges": opt.finger_friction_scale, "shared_random": True})}
               if tuple(opt.finger_friction_scale) != (1.0, 1.0) else {}),
            **({"reset_from_states": EventTermCfg(func=reset_from_states, mode="reset", params={"path": opt.reset_states, "fraction": opt.reset_state_fraction})}
               if opt.reset_state_fraction > 0 else {}),
            **({"reset_from_bank": EventTermCfg(func=reset_from_bank, mode="reset", params={"cfg": opt.bank, "arm_noise": opt.arm_noise})}
               if opt.bank is not None else {}),
        },
        curriculum=({"bank": CurriculumTermCfg(func=bank_outcomes, params={"cfg": opt.bank})} if opt.bank is not None else {}),
        rewards={
            "reach": RewardTermCfg(func=reward_reach, weight=1.0),
            "lift": RewardTermCfg(func=reward_lift, weight=2.0),
            "carry": RewardTermCfg(func=reward_carry, weight=4.0),
            "on_shelf": RewardTermCfg(func=reward_on_shelf, weight=7.0),
            "release": RewardTermCfg(func=reward_release, weight=3.0),
            "success": RewardTermCfg(func=reward_success, weight=10.0),
            "leaning": RewardTermCfg(func=penalty_leaning, weight=-0.2),
            "gripper_toggle": RewardTermCfg(func=penalty_gripper_toggle, weight=-0.1),
            "action_rate": RewardTermCfg(func=penalty_action_rate, weight=-0.02),
            "tipped": RewardTermCfg(func=penalty_tipped, weight=-1.0),
        },
        terminations={
            "time_out": TerminationTermCfg(func=base_terminations.time_out, time_out=True),
            "object_lost": TerminationTermCfg(func=object_lost),
        },
        metrics={"success": MetricsTermCfg(func=reward_success, reduce="last"),
                 "success_ever": MetricsTermCfg(func=reward_success, reduce="max"),
                 "lifted": MetricsTermCfg(func=lifted, reduce="max"),
                 "leaning": MetricsTermCfg(func=penalty_leaning, reduce="mean")},
        sim=SimulationCfg(nconmax=40, njmax=300,
                          mujoco=MujocoCfg(timestep=opt.physics_dt, iterations=60, ls_iterations=20, impratio=10, cone="elliptic")),
        decimation=decimation,
        episode_length_s=opt.episode_s,
    )

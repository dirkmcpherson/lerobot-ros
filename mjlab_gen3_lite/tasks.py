"""Task registration. Import this module before using mjlab's task registry
(``python -m mjlab_gen3_lite.train`` does)."""

import dataclasses

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.registry import register_mjlab_task

from . import t1
from .bank import FAMILIES, BankConfig
from .sgs import SgsConfig

TEACHER = "Gen3Lite-T1-Teacher"
# The reset comparison (plan, section 5). The three differ only in which states of one
# fixed pool an episode may start from and how they are drawn: the scene, its
# randomization and PPO are the teacher's.
BANK_ARMS = {
    "Gen3Lite-T1-Bank-Start": (("start",), "uniform"),  # the reset pose only
    "Gen3Lite-T1-Bank-Uniform": (FAMILIES, "uniform"),  # every family, drawn equally
    "Gen3Lite-T1-Bank-SGS": (FAMILIES, "sgs"),  # every family, Success Guided Sampling
}


def teacher_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(256, 256, 128), activation="elu", obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
        ),
        critic=RslRlModelCfg(hidden_dims=(256, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005, num_learning_epochs=5,
            num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="gen3_lite_t1_teacher", save_interval=100, num_steps_per_env=32, max_iterations=3000,
    )


def training_options() -> t1.T1Options:
    """The scene is calibrated to the real arm (assets.py); training randomizes around
    that by what the recordings leave open, not by the wide guesses used before them.

    Arm lag 0.7 to 1.4 times the measured 20 to 32 ms plus up to 10 ms of delay; the
    joints settle up to 0.17 degree from their command (measured: up to 0.1); gripper
    1.1 to 2.0 driver units/s (measured 1.52); the open gripper reads 0 to -0.08
    (measured -0.07 falling to -0.02) and the empty closed one 0.81 to 0.85 (measured
    0.83). Not measured: the cylinder's mass (0.5 to 2.5 times 85 g) and the pads'
    friction (0.4 to 1 times the restock value). The teacher is told the object's
    position up to 8 mm off in x and y, constant over an episode: a mark and a hand.
    Half of the episodes start already holding the cylinder (see reset_states.py)."""
    return t1.T1Options(
        observation_noise=True, period_jitter_s=0.01, arm_noise=0.05, reset_state_fraction=0.5,
        arm_damping_scale=(0.7, 1.4), delay_range_s=(0.0, 0.01), command_bias_rad=0.003,
        gripper_damping_scale=(0.75, 1.35), gripper_open_rest=(0.0, 0.08), gripper_closed_stop=(0.81, 0.85),
        object_mass_scale=(0.5, 2.5), finger_friction_scale=(0.4, 1.0), object_position_bias_m=0.008)


def bank_options(families: tuple[str, ...], sampler: str, history: int = 25) -> t1.T1Options:
    """The teacher's training scene with every episode started from the reset bank.

    The pool is a quarter of the number of environments (BankConfig.size), which at 32
    steps per iteration and 150-step episodes is 0.85 visits per state per iteration
    under uniform draws. The paper keeps 100 outcomes per state; here that would be 120
    iterations of a 600-iteration run, so a state the policy has learned would go on
    counting as unsolved for a fifth of training. 25 is about 30 iterations. This is a
    choice made here, not the paper's value."""
    return dataclasses.replace(training_options(), reset_state_fraction=0.0,
                               bank=BankConfig(families=tuple(families), sampler=sampler, sgs=SgsConfig(history=history)))


def teacher_env_cfg(play: bool = False):
    """Play: the calibrated scene as it is, 16 environments."""
    return t1.t1_env_cfg(t1.T1Options(num_envs=16) if play else training_options())


register_mjlab_task(task_id=TEACHER, env_cfg=teacher_env_cfg(), play_env_cfg=teacher_env_cfg(play=True), rl_cfg=teacher_ppo_cfg())
for _task, (_families, _sampler) in BANK_ARMS.items():
    register_mjlab_task(
        task_id=_task, env_cfg=t1.t1_env_cfg(bank_options(_families, _sampler)), play_env_cfg=teacher_env_cfg(play=True),
        rl_cfg=dataclasses.replace(teacher_ppo_cfg(), experiment_name="gen3_lite_t1_bank_" + _task.rsplit("-", 1)[1].lower(), save_interval=50))

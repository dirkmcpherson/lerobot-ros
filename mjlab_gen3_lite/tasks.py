"""Task registration. Import this module before using mjlab's task registry
(``python -m mjlab_gen3_lite.train`` does)."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.registry import register_mjlab_task

from . import t1

TEACHER = "Gen3Lite-T1-Teacher"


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


def teacher_env_cfg(play: bool = False):
    """Training: nominal dynamics plus the randomization that has a measured basis so
    far (observation noise, command timing). Controller mode, delay and gains get their
    ranges from system identification (gate G3) before any real-arm claim."""
    # Half of the training episodes start already holding the cylinder (see reset_states.py).
    opt = t1.T1Options(observation_noise=not play, period_jitter_s=0.0 if play else 0.01, arm_noise=0.0 if play else 0.05,
                       reset_state_fraction=0.0 if play else 0.5,
                       # Gripper closing speed 0.27 to 2.9 driver units/s (see T1Options).
                       gripper_damping_scale=(1.0, 1.0) if play else (0.1, 1.5))
    if play:
        opt.num_envs = 16
    return t1.t1_env_cfg(opt)


register_mjlab_task(task_id=TEACHER, env_cfg=teacher_env_cfg(), play_env_cfg=teacher_env_cfg(play=True), rl_cfg=teacher_ppo_cfg())

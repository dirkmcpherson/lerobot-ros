"""mjlab's training entry point with this package's tasks registered.

    WANDB_MODE=disabled python -m mjlab_gen3_lite.train Gen3Lite-T1-Teacher \
        --env.scene.num-envs 2048 --agent.logger tensorboard --agent.max-iterations 3000
"""

from mjlab.scripts.train import main

from . import tasks  # noqa: F401  (registers the tasks)

if __name__ == "__main__":
    main()

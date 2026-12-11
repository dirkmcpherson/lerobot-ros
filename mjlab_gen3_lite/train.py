"""mjlab's training entry point with this package's tasks registered.

    WANDB_MODE=disabled python -m mjlab_gen3_lite.train Gen3Lite-T1-Teacher \
        --env.scene.num-envs 2048 --agent.logger tensorboard --agent.max-iterations 3000

Runs are written under runs/sim2real (git-ignored) unless --log-root says otherwise.
mjlab's own default, logs/rsl_rl, is not ignored in this repository.
"""

import sys

from mjlab.scripts.train import main

from . import tasks  # noqa: F401  (registers the tasks)

if __name__ == "__main__":
    if not any(arg == "--log-root" or arg.startswith("--log-root=") for arg in sys.argv[1:]):
        sys.argv += ["--log-root", "runs/sim2real"]
    main()

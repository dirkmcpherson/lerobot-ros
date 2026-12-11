"""Cut a few of a teacher's simulated episodes into action sequences to replay on the arm.

    python -m mjlab_gen3_lite.evaluate --policy-dir <export> --num-envs 64 --marks 0 3 16 19 9 --dump rollouts.npz
    python -m mjlab_gen3_lite.export_replay rollouts.npz --out config/sim2real/replay --prefix t1_run6

Each file holds ``actions`` (K, 4): x, y, z in [-1, 1] and the gripper code, exactly what
the policy sent, up to a second after it succeeded. On the arm they are driven open
loop by ``sim2real_gen3_lite.sysid.record --plan_file=...``. In an EMPTY workspace the
recording is given to the fit with ``--validate``: does the model fitted on small
moves near the reset pose predict the arm on policy-like motion across the tool box?
With the cylinder on the mark the sequence started from and the shelf in place it is the
first contact test: does the real gripper pick up and place what the simulated one did?

When the rollouts started on grid marks (``evaluate --marks``) there is one file per mark,
named for it; otherwise ``--count`` files spread over the start region.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def choose(start: np.ndarray, first: np.ndarray, mark: np.ndarray, count: int) -> list[tuple[str, int]]:
    """(name, environment) of the episodes to cut. On grid marks: per mark, the successful
    episode of median length. Otherwise ``count`` successful ones spread over the region."""
    ok = np.flatnonzero(first >= 0)
    if (mark >= 0).any():
        chosen = []
        for m in sorted(set(mark[mark >= 0].tolist())):
            here = ok[mark[ok] == m]
            if len(here) == 0:
                raise SystemExit(f"no successful episode from mark {m}")
            chosen.append((f"mark{m}", int(here[np.argsort(first[here], kind="stable")[len(here) // 2]])))
        return chosen
    if len(ok) < count:
        raise SystemExit(f"only {len(ok)} successful episodes")
    # Spread over the start region: order by angle around its centre and take evenly spaced ones.
    centre = start[ok, :2].mean(axis=0)
    order = ok[np.argsort(np.arctan2(*(start[ok, :2] - centre).T[::-1]))]
    return [(str(i), int(env)) for i, env in enumerate(order[np.linspace(0, len(order) - 1, count).round().astype(int)])]


def export(rollouts: str, out: str, count: int = 5, tail_steps: int = 10, prefix: str = "t1_teacher") -> list[Path]:
    with np.load(rollouts, allow_pickle=False) as f:
        actions, start, first = f["action"], f["object_start"], f["first_success_step"]
        mark = f["mark"] if "mark" in f.files else np.full(len(first), -1)
        contract_hash = str(f["contract_hash"])
    Path(out).mkdir(parents=True, exist_ok=True)
    paths = []
    for name, env in choose(start, first, mark, count):
        seq = actions[: int(first[env]) + 1 + tail_steps, env].astype(np.float32)
        path = Path(out) / f"{prefix}_{name}.npz"
        np.savez_compressed(path, actions=seq, meta=json.dumps({
            "contract_hash": contract_hash, "object_start": [round(float(v), 4) for v in start[env]],
            "mark": int(mark[env]), "steps_to_success": int(first[env]), "source": Path(rollouts).name}))
        paths.append(path)
        offset = seq[:, :3].cumsum(axis=0)
        print(f"{path}: {len(seq)} actions; summed x, y, z action range {offset.min(axis=0).round(1).tolist()} to "
              f"{offset.max(axis=0).round(1).tolist()} units; gripper closes at step {int(np.argmax(seq[:, 3] == 0))}")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rollouts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--prefix", default="t1_teacher")
    args = ap.parse_args()
    export(args.rollouts, args.out, args.count, prefix=args.prefix)


if __name__ == "__main__":
    main()

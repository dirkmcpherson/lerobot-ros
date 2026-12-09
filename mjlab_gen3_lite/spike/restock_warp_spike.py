"""MuJoCo Warp spike on the restock scene: fidelity against CPU MuJoCo, physics throughput,
batch-render throughput. Run in the mjlab-spike env:

    python spike.py cpu | warp_replay | throughput N | render N RES [ncam]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/j/workspace/kinova_restock_10hz")
sys.path.insert(0, str(REPO))
XML = REPO / "kinova_restock/assets/kinova_gen3lite_restock.xml"
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
SUBSTEPS = 80


def vram_mb() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def load_demos():
    import pyarrow.parquet as pq

    eps = json.loads((REPO / "dataset/meta/episodes_bank.json").read_text())
    t = pq.read_table(REPO / "dataset/data/chunk-000/file-000.parquet", columns=["action", "episode_index"]).to_pydict()
    act, idx = np.asarray(t["action"], np.float64), np.asarray(t["episode_index"])
    return eps, [act[idx == e["episode_index"]] for e in eps]


def grip_targets(g01):
    g01 = np.clip(np.asarray(g01, float), 0.0, 1.0)
    theta = -0.09 + (1.0 - g01) * 1.05
    tip = -0.676 * theta + 0.149
    return np.stack([-theta, theta, tip, tip], -1)


def cpu_replay():
    from kinova_restock.env import KinovaRestockEnv
    import mujoco

    eps, acts = load_demos()
    env = KinovaRestockEnv(obs_mode="state", action_mode="physical", reward_mode="staged", max_steps=2000,
                           terminate_on_home=False)
    finals, homes, t0, nsteps = [], [], time.perf_counter(), 0
    for i, a in enumerate(acts):
        env.reset(options={"episode_index": i})
        home = False
        for row in a:
            _, _, _, _, info = env.step(row)
            home = home or bool(info.get("home"))
            nsteps += 1
        finals.append(env.data.qpos[env.q_can_adr:env.q_can_adr + 7].copy())
        homes.append(home)
    dt = time.perf_counter() - t0
    np.save(OUT / "cpu_final_can.npy", np.array(finals))
    np.save(OUT / "cpu_home.npy", np.array(homes))
    print(f"CPU mujoco {mujoco.__version__}: HOME {sum(homes)}/52; {nsteps} control steps in {dt:.1f} s "
          f"= {nsteps / dt:.0f} control steps/s = {nsteps * SUBSTEPS / dt:.0f} physics steps/s (1 thread)")


def setup_warp(nworld, nconmax=48, njmax=160):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.quiet = True
    mjm = mujoco.MjModel.from_xml_path(str(XML))
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=nconmax, njmax=njmax)
    return mujoco, mjw, wp, mjm, m, d


def addresses(mujoco, mjm):
    arm = [mjm.jnt_qposadr[mjm.joint(f"joint_{k}").id] for k in range(1, 7)]
    fing = [mjm.jnt_qposadr[mjm.joint(n).id] for n in ("left_finger_bottom_joint", "right_finger_bottom_joint",
                                                        "left_finger_tip_joint", "right_finger_tip_joint")]
    can, goal = mjm.jnt_qposadr[mjm.joint("bottle_free").id], mjm.jnt_qposadr[mjm.joint("goal_free").id]
    return arm, fing, can, goal


def initial_qpos(mujoco, mjm, eps, nworld):
    arm, fing, can, goal = addresses(mujoco, mjm)
    q = np.tile(mjm.qpos0.copy(), (nworld, 1))
    for w in range(nworld):
        e = eps[w % len(eps)]
        q[w, arm] = e["q_init"]
        q[w, fing] = grip_targets(e["g_init_01"])
        q[w, can:can + 3], q[w, can + 3:can + 7] = e["can_init_pos"], e["can_init_quat"]
        q[w, goal:goal + 3], q[w, goal + 3:goal + 7] = [0.6811, -0.2293, 0.2205], [1, 0, 0, 0]
    return q


def warp_replay():
    """All 52 demos in parallel worlds; compare final can pose with the CPU replay."""
    eps, acts = load_demos()
    n = len(eps)
    mujoco, mjw, wp, mjm, m, d = setup_warp(n)
    arm, fing, can, goal = addresses(mujoco, mjm)
    d.qpos.assign(initial_qpos(mujoco, mjm, eps, n).astype(np.float32))
    d.qvel.zero_()
    T = max(len(a) for a in acts)
    ctrl = np.zeros((T, n, mjm.nu), np.float32)
    for w, a in enumerate(acts):
        a = np.concatenate([a, np.repeat(a[-1:], T - len(a), 0)])
        ctrl[:, w, :6], ctrl[:, w, 6:10] = a[:, :6], grip_targets(a[:, 6])
    lens = np.array([len(a) for a in acts])
    final = np.zeros((n, 7))
    with wp.ScopedCapture() as cap:
        for _ in range(SUBSTEPS):
            mjw.step(m, d)
    t0 = time.perf_counter()
    for t in range(T):
        d.ctrl.assign(ctrl[t])
        wp.capture_launch(cap.graph)
        done = np.flatnonzero(lens == t + 1)
        if done.size:
            q = d.qpos.numpy()
            final[done] = q[done, can:can + 7]
    wp.synchronize()
    dt = time.perf_counter() - t0
    cpu = np.load(OUT / "cpu_final_can.npy")
    cpu_home = np.load(OUT / "cpu_home.npy")
    err = np.linalg.norm(final[:, :3] - cpu[:, :3], axis=1)
    goal_xy = np.array([0.6811, -0.2293])
    up = 1 - 2 * (final[:, 4] ** 2 + final[:, 5] ** 2)
    near = (np.linalg.norm(final[:, :2] - goal_xy, axis=1) <= 0.081) & (up > 0.94) & (final[:, 2] > 0.20)
    cpu_up = 1 - 2 * (cpu[:, 4] ** 2 + cpu[:, 5] ** 2)
    cpu_near = (np.linalg.norm(cpu[:, :2] - goal_xy, axis=1) <= 0.081) & (cpu_up > 0.94) & (cpu[:, 2] > 0.20)
    print(f"Warp replay, 52 worlds, {T} control steps x {SUBSTEPS}: {dt:.1f} s "
          f"({T * SUBSTEPS / dt:.0f} batched physics steps/s)")
    print(f"  final can upright beside the goal can (proxy for HOME): warp {near.sum()}/52, cpu {cpu_near.sum()}/52 "
          f"(cpu tracker HOME {cpu_home.sum()}/52)")
    print(f"  final can position, warp vs cpu: median {np.median(err) * 100:.2f} cm, p90 {np.percentile(err, 90) * 100:.2f} cm, "
          f"max {err.max() * 100:.2f} cm; within 1 cm: {(err < 0.01).sum()}/52")
    print(f"  nans {np.isnan(final).any()}  ncon max/world seen now {int(d.nacon.numpy()[0])}/{n}")
    np.save(OUT / "warp_final_can.npy", final)


def throughput(nworld):
    eps, acts = load_demos()
    v0 = vram_mb()
    mujoco, mjw, wp, mjm, m, d = setup_warp(nworld)
    arm, fing, can, goal = addresses(mujoco, mjm)
    d.qpos.assign(initial_qpos(mujoco, mjm, eps, nworld).astype(np.float32))
    # each world replays its demo's first 6 s, so the timing includes reach, grasp and carry contacts
    T = 60
    ctrl = np.zeros((T, nworld, mjm.nu), np.float32)
    for w in range(nworld):
        a = acts[w % len(acts)]
        k = (np.arange(T) * max(1, len(a) // T)).clip(max=len(a) - 1)  # time-compressed: whole demo in 6 s
        ctrl[:, w, :6], ctrl[:, w, 6:10] = a[k, :6], grip_targets(a[k, 6])
    with wp.ScopedCapture() as cap:
        for _ in range(SUBSTEPS):
            mjw.step(m, d)
    wp.synchronize()
    t0 = time.perf_counter()
    for t in range(T):
        d.ctrl.assign(ctrl[t])
        wp.capture_launch(cap.graph)
    wp.synchronize()
    dt = time.perf_counter() - t0
    q = d.qpos.numpy()
    print(f"nworld {nworld}: {T} control steps ({T * SUBSTEPS} physics) in {dt:.2f} s -> "
          f"{nworld * T / dt:,.0f} env control steps/s, {nworld * T * SUBSTEPS / dt:,.0f} env physics steps/s; "
          f"VRAM +{vram_mb() - v0} MiB; nan worlds {int(np.isnan(q).any(1).sum())}; "
          f"can lifted in {(q[:, can + 2] > 0.14).mean() * 100:.0f}% of worlds")


def render(nworld, res, ncam=2):
    from PIL import Image

    eps, acts = load_demos()
    v0 = vram_mb()
    mujoco, mjw, wp, mjm, m, d = setup_warp(nworld)
    d.qpos.assign(initial_qpos(mujoco, mjm, eps, nworld).astype(np.float32))
    mjw.forward(m, d)
    names = ["top", "wrist", "scene"][:ncam]
    ids = [mjm.camera(nm).id for nm in names]
    active = [i in ids for i in range(mjm.ncam)]
    rc = mjw.create_render_context(mjm, nworld=nworld, cam_res=[(res, res)] * ncam, render_rgb=[True] * ncam,
                                   render_depth=[False] * ncam, cam_active=active, use_textures=True, use_shadows=False)
    v1 = vram_mb()

    def frame():
        mjw.refit_bvh(m, d, rc)
        mjw.render(m, d, rc)

    frame()
    wp.synchronize()
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        frame()
    wp.synchronize()
    dt = (time.perf_counter() - t0) / n
    imgs = []
    for k in range(ncam):
        out = wp.zeros((nworld, res, res), dtype=wp.vec3)
        mjw.get_rgb(rc, k, out)
        imgs.append((np.clip(out.numpy()[:4], 0, 1) * 255).astype(np.uint8))
    # world 0..3, cameras side by side
    sheet = np.concatenate([np.concatenate([imgs[k][w] for k in range(ncam)], 1) for w in range(4)], 0)
    Image.fromarray(sheet).resize((sheet.shape[1] * (256 // res or 1), sheet.shape[0] * (256 // res or 1)), Image.NEAREST).save(
        OUT / f"warp_render_{res}_{ncam}cam.png")
    print(f"render nworld {nworld}, {ncam} cams at {res}x{res}: {dt * 1000:.1f} ms per batch -> "
          f"{nworld / dt:,.0f} env frames/s ({nworld * ncam / dt:,.0f} images/s); VRAM model+data +{v1 - v0} MiB incl. render ctx, "
          f"total now +{vram_mb() - v0} MiB")


def cpu_render(res):
    """CPU MuJoCo reference images for the same four starts (needs MUJOCO_GL=egl)."""
    import mujoco
    from PIL import Image

    eps, _ = load_demos()
    mjm = mujoco.MjModel.from_xml_path(str(XML))
    mjd = mujoco.MjData(mjm)
    q = initial_qpos(mujoco, mjm, eps, 4)
    r = mujoco.Renderer(mjm, res, res)
    rows = []
    t0 = time.perf_counter()
    for w in range(4):
        mjd.qpos[:] = q[w]
        mujoco.mj_forward(mjm, mjd)
        row = []
        for cam in ("top", "wrist"):
            r.update_scene(mjd, camera=cam)
            row.append(r.render().copy())
        rows.append(np.concatenate(row, 1))
    dt = (time.perf_counter() - t0) / 8
    sheet = np.concatenate(rows, 0)
    Image.fromarray(sheet).resize((sheet.shape[1] * (256 // res or 1), sheet.shape[0] * (256 // res or 1)), Image.NEAREST).save(
        OUT / f"cpu_render_{res}.png")
    print(f"CPU mujoco.Renderer {res}x{res}: {dt * 1000:.2f} ms per image ({1 / dt:,.0f} images/s, one thread, incl. forward)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cpu":
        cpu_replay()
    elif cmd == "warp_replay":
        warp_replay()
    elif cmd == "throughput":
        throughput(int(sys.argv[2]))
    elif cmd == "render":
        render(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif cmd == "cpu_render":
        cpu_render(int(sys.argv[2]))

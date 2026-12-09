"""Where a fixed camera is in the robot's base frame, from one image of a ChArUco board
and a few touches of the tool tip on known board corners. Moves nothing.

  1. Print the board (``--print-board board.png``; default 5 x 7 squares of 30 mm; check
     the printed square size with a ruler and pass the measured value).
  2. Tape it flat on the table in view of the camera. Save one camera frame.
  3. Touch the tool tip to four or more of the board's inner corners (ids are drawn by
     ``--print-board``), spread over the board, and note the tool position each time
     (``ee.x ee.y ee.z`` from the robot's observation). Write them to a JSON file:
         {"tip_offset": [0, 0, 0.0], "touches": [{"corner": 0, "tool": [x, y, z]}, ...]}
     ``tip_offset`` is the touching point in the tool frame's axes at the frozen
     orientation, as a base-frame offset from the tool position (metres).
  4. Solve:
         python -m sim2real_gen3_lite.calib.camera_pose --image frame.png \
             --intrinsics 610 610 320 240 --touches touches.json --out camera_pose.json

The result holds the camera pose in the base frame (position, quaternion w x y z, OpenCV
axes: x right, y down, z forward), the board pose, and three residuals: reprojection of
the board corners (pixels), the touch registration (mm), and the same leaving each touch
out in turn (mm). Repeat the whole procedure after re-taping the board to get the
repeatability the plan's camera randomization is set from.

``--overlay out.png`` draws the tool box of the robot configuration and the touched
points into the image, to check by eye that the pose is right.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class BoardSpec:
    squares_x: int = 5
    squares_y: int = 7
    square_m: float = 0.030
    marker_m: float = 0.022
    dictionary: str = "DICT_4X4_50"

    def board(self) -> "cv2.aruco.CharucoBoard":
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_m, self.marker_m, d)

    def corners(self) -> np.ndarray:
        """Inner corners in the board frame (metres), indexed by ChArUco corner id."""
        return np.asarray(self.board().getChessboardCorners(), float)

    def image(self, px_per_m: float = 4000.0, margin_px: int = 0) -> np.ndarray:
        size = (int(round(self.squares_x * self.square_m * px_per_m)), int(round(self.squares_y * self.square_m * px_per_m)))
        return self.board().generateImage(size, marginSize=margin_px)


def quaternion_wxyz(rot: np.ndarray) -> list[float]:
    t = np.trace(rot)
    if t > 0:
        s = 2 * np.sqrt(t + 1.0)
        q = [0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(rot)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1.0 + rot[i, i] - rot[j, j] - rot[k, k])
        q = [0.0] * 4
        q[0], q[1 + i], q[1 + j], q[1 + k] = (rot[k, j] - rot[j, k]) / s, 0.25 * s, (rot[j, i] + rot[i, j]) / s, (rot[k, i] + rot[i, k]) / s
    q = np.array(q)
    return (q * np.sign(q[0] or 1.0)).tolist()


def transform(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rot, np.ravel(pos)
    return out


def board_in_camera(image: np.ndarray, spec: BoardSpec, intrinsics, distortion=None) -> dict:
    """Board pose in the camera frame from one image: {"T", "reprojection_px", "corners"}."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fx, fy, cx, cy = intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    dist = np.zeros(5) if distortion is None else np.asarray(distortion, float)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(spec.board()).detectBoard(gray)
    if ids is None or len(ids) < 6:
        raise RuntimeError(f"Found {0 if ids is None else len(ids)} board corners; need at least 6. Is the whole board in view and sharp?")
    obj = spec.corners()[ids.ravel()]
    img = corners.reshape(-1, 2).astype(float)
    ok, rvec, tvec = cv2.solvePnP(obj, img, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    proj, _ = cv2.projectPoints(obj, rvec, tvec, k, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return {"T": transform(cv2.Rodrigues(rvec)[0], tvec), "reprojection_px": err, "corners": int(len(ids))}


def rigid_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation taking ``src`` points onto ``dst`` (least squares)."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, cd - rot @ cs


def board_in_base(spec: BoardSpec, touches: list[dict], tip_offset=(0.0, 0.0, 0.0)) -> dict:
    """Board pose in the base frame from tool-tip touches on board corners."""
    if len(touches) < 4:
        raise RuntimeError("Need at least four touches, spread over the board (not in a line).")
    board_pts = spec.corners()[[int(t["corner"]) for t in touches]]
    base_pts = np.array([t["tool"] for t in touches], float) + np.asarray(tip_offset, float)
    spread = np.linalg.svd(board_pts - board_pts.mean(axis=0), compute_uv=False)
    if spread[1] < 0.02:
        raise RuntimeError("The touched corners are nearly in a line; touch corners spread in both directions.")
    rot, pos = rigid_fit(board_pts, base_pts)
    resid = np.linalg.norm(board_pts @ rot.T + pos - base_pts, axis=1)
    loo = []
    if len(touches) >= 5:
        for i in range(len(touches)):
            keep = np.arange(len(touches)) != i
            r, p = rigid_fit(board_pts[keep], base_pts[keep])
            loo.append(float(np.linalg.norm(r @ board_pts[i] + p - base_pts[i])))
    return {"T": transform(rot, pos), "residual_m": resid.tolist(), "leave_one_out_m": loo}


def solve(image: np.ndarray, spec: BoardSpec, intrinsics, touches: list[dict], tip_offset=(0.0, 0.0, 0.0), distortion=None) -> dict:
    cam = board_in_camera(image, spec, intrinsics, distortion)
    base = board_in_base(spec, touches, tip_offset)
    t_base_cam = base["T"] @ np.linalg.inv(cam["T"])
    return {
        "position": t_base_cam[:3, 3].tolist(), "quaternion": quaternion_wxyz(t_base_cam[:3, :3]),
        "T_base_camera": t_base_cam.tolist(), "T_base_board": base["T"].tolist(),
        "intrinsics": list(map(float, intrinsics)), "image_size": [int(image.shape[0]), int(image.shape[1])],
        "board_corners_found": cam["corners"], "reprojection_px": cam["reprojection_px"],
        "touch_residual_mm": [round(v * 1000, 3) for v in base["residual_m"]],
        "touch_leave_one_out_mm": [round(v * 1000, 3) for v in base["leave_one_out_m"]],
    }


def project(points_base: np.ndarray, t_base_cam: np.ndarray, intrinsics, distortion=None) -> np.ndarray:
    """Base-frame points (N, 3) to pixels (N, 2)."""
    fx, fy, cx, cy = intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    t_cam_base = np.linalg.inv(np.asarray(t_base_cam, float))
    dist = np.zeros(5) if distortion is None else np.asarray(distortion, float)
    px, _ = cv2.projectPoints(np.asarray(points_base, float), cv2.Rodrigues(t_cam_base[:3, :3])[0], t_cam_base[:3, 3], k, dist)
    return px.reshape(-1, 2)


def pose_difference(a: dict, b: dict) -> tuple[float, float]:
    """(metres, degrees) between two results of ``solve``: the repeatability."""
    ta, tb = np.array(a["T_base_camera"]), np.array(b["T_base_camera"])
    r = ta[:3, :3].T @ tb[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)))
    return float(np.linalg.norm(ta[:3, 3] - tb[:3, 3])), float(angle)


def draw_overlay(image: np.ndarray, result: dict, box_min, box_max, touches: list[dict]) -> np.ndarray:
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    lo, hi = np.asarray(box_min, float), np.asarray(box_max, float)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    px = project(c, result["T_base_camera"], result["intrinsics"]).round().astype(int)
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                cv2.line(out, tuple(map(int, px[i])), tuple(map(int, px[j])), (0, 200, 255), 1, cv2.LINE_AA)
    for p in project(np.array([t["tool"] for t in touches]), result["T_base_camera"], result["intrinsics"]):
        cv2.drawMarker(out, tuple(map(int, p.round())), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--print-board", default="", help="write the board image to this file and exit")
    ap.add_argument("--square-mm", type=float, default=30.0)
    ap.add_argument("--marker-mm", type=float, default=22.0)
    ap.add_argument("--image")
    ap.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"))
    ap.add_argument("--distortion", type=float, nargs="*", default=None)
    ap.add_argument("--touches")
    ap.add_argument("--out", default="")
    ap.add_argument("--overlay", default="")
    ap.add_argument("--box", type=float, nargs=6, default=[0.15, 0.03, 0.04, 0.43, 0.29, 0.40], help="tool box drawn in the overlay")
    args = ap.parse_args()
    spec = BoardSpec(square_m=args.square_mm / 1000, marker_m=args.marker_mm / 1000)
    if args.print_board:
        img = cv2.cvtColor(spec.image(px_per_m=8000, margin_px=0), cv2.COLOR_GRAY2BGR)
        for i, (x, y, _) in enumerate(spec.corners()):
            cv2.putText(img, str(i), (int(x * 8000) + 4, int(y * 8000) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(args.print_board, img)
        w, h = spec.squares_x * spec.square_m * 1000, spec.squares_y * spec.square_m * 1000
        print(f"Wrote {args.print_board}. Print it at {w:.0f} x {h:.0f} mm (no scaling) and measure a square.")
        return
    if not (args.image and args.intrinsics and args.touches):
        ap.error("--image, --intrinsics and --touches are required")
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read {args.image}")
    body = json.loads(Path(args.touches).read_text())
    result = solve(image, spec, args.intrinsics, body["touches"], body.get("tip_offset", (0, 0, 0)), args.distortion)
    print(f"Camera at {np.round(result['position'], 4).tolist()} m in the base frame.\n"
          f"Board corners found: {result['board_corners_found']}, reprojection {result['reprojection_px']:.2f} px.\n"
          f"Touch residuals (mm): {result['touch_residual_mm']}; leaving one out: {result['touch_leave_one_out_mm']}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    if args.overlay:
        cv2.imwrite(args.overlay, draw_overlay(image, result, args.box[:3], args.box[3:], body["touches"]))


if __name__ == "__main__":
    main()

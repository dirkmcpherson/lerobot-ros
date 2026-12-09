"""Camera pose from a rendered ChArUco board and simulated touches. No hardware."""

import cv2
import numpy as np
import pytest

from sim2real_gen3_lite.calib.camera_pose import BoardSpec, pose_difference, project, rigid_fit, solve

K = (600.0, 600.0, 320.0, 240.0)
SIZE = (480, 640)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Camera pose in the base frame, OpenCV axes (z forward, y down)."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = np.stack([x, np.cross(z, x), z], axis=1), eye
    return t


def render(spec, t_base_cam, t_base_board, px_per_m=4000.0):
    """What the camera sees of the board lying in the base frame: a homography of its image."""
    board_img = spec.image(px_per_m)
    t_cam_board = np.linalg.inv(t_base_cam) @ t_base_board
    k = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1.0]])
    h = k @ np.column_stack([t_cam_board[:3, 0], t_cam_board[:3, 1], t_cam_board[:3, 3]]) @ np.diag([1 / px_per_m, 1 / px_per_m, 1.0])
    return cv2.warpPerspective(board_img, h, (SIZE[1], SIZE[0]), flags=cv2.INTER_AREA, borderValue=128)


def scene(yaw=0.4, cam=(0.75, -0.25, 0.55)):
    spec = BoardSpec()
    c, s = np.cos(yaw), np.sin(yaw)
    t_base_board = np.eye(4)
    # A printed board lying face up: its x and y run along the table, its z into the table.
    t_base_board[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
    t_base_board[:3, 3] = [0.25, 0.22, 0.0]
    t_base_cam = look_at(np.array(cam), [0.32, 0.14, 0.0])
    return spec, t_base_board, t_base_cam


def touches_for(spec, t_base_board, ids, noise=0.0, seed=0, tip=(0.0, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    pts = spec.corners()[ids] @ t_base_board[:3, :3].T + t_base_board[:3, 3]
    return [{"corner": int(i), "tool": (p - tip + rng.normal(scale=noise, size=3)).tolist()} for i, p in zip(ids, pts, strict=True)]


def test_recovers_the_camera_pose_from_a_rendered_board_and_exact_touches():
    spec, t_base_board, t_base_cam = scene()
    image = render(spec, t_base_cam, t_base_board)
    tip = np.array([0.0, 0.0, -0.01])
    result = solve(image, spec, K, touches_for(spec, t_base_board, [0, 3, 12, 20, 23], tip=tip), tip_offset=tip)
    assert result["board_corners_found"] >= 20 and result["reprojection_px"] < 0.5
    np.testing.assert_allclose(result["position"], t_base_cam[:3, 3], atol=0.003)
    assert pose_difference(result, {"T_base_camera": t_base_cam.tolist()})[1] < 0.3
    assert max(result["touch_residual_mm"]) < 0.01 and max(result["touch_leave_one_out_mm"]) < 0.01
    # a point on the table lands where the camera sees it
    target = np.array([[0.30, 0.15, 0.0]])
    np.testing.assert_allclose(project(target, result["T_base_camera"], K), project(target, t_base_cam, K), atol=1.5)


def test_touch_noise_shows_up_in_the_residuals_and_repeatability():
    spec, t_base_board, t_base_cam = scene()
    image = render(spec, t_base_cam, t_base_board)
    ids = [0, 3, 8, 12, 15, 20, 23]
    a = solve(image, spec, K, touches_for(spec, t_base_board, ids, noise=0.001, seed=1))
    b = solve(image, spec, K, touches_for(spec, t_base_board, ids, noise=0.001, seed=2))
    assert 0.1 < max(a["touch_leave_one_out_mm"]) < 6.0
    shift, angle = pose_difference(a, b)
    assert 0.0 < shift < 0.02 and angle < 2.0


def test_refuses_too_few_or_collinear_touches_and_a_missing_board():
    spec, t_base_board, t_base_cam = scene()
    image = render(spec, t_base_cam, t_base_board)
    with pytest.raises(RuntimeError, match="four"):
        solve(image, spec, K, touches_for(spec, t_base_board, [0, 3, 20]))
    with pytest.raises(RuntimeError, match="line"):
        solve(image, spec, K, touches_for(spec, t_base_board, [0, 1, 2, 3]))
    with pytest.raises(RuntimeError, match="board corners"):
        solve(np.full(SIZE, 128, np.uint8), spec, K, touches_for(spec, t_base_board, [0, 3, 20, 23]))


def test_rigid_fit_is_a_proper_rotation():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(6, 3))
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot *= np.sign(np.linalg.det(rot))
    r, p = rigid_fit(src, src @ rot.T + [0.1, 0.2, 0.3])
    np.testing.assert_allclose(r, rot, atol=1e-9)
    np.testing.assert_allclose(p, [0.1, 0.2, 0.3], atol=1e-9)

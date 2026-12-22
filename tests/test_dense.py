import cv2
import numpy as np
import pytest

from sfm.config import SfMConfig
from sfm.dense import View, densify, merge_depths, rectify_pair, voxel_downsample
from sfm.evaluation import evaluate_dense
from sfm.geometry import apply_homography
from sfm.synthetic import ROOM, look_at, render_planes, room_cameras, room_planes

K = np.array([[500.0, 0.0, 319.5], [0.0, 500.0, 239.5], [0.0, 0.0, 1.0]])


def two_views(second_on_left: bool):
    C1 = np.array([0.0, 0.5, -6.0])
    C2 = C1 + np.array([-1.0 if second_on_left else 1.0, 0.15, 0.4])
    R1, t1 = look_at(C1, np.zeros(3))
    R2, t2 = look_at(C2, np.array([0.3, -0.2, 0.0]))  # different viewing direction
    return View("a", "", K, R1, t1, 640, 480), View("b", "", K, R2, t2, 640, 480)


@pytest.mark.parametrize("second_on_left", [False, True])
def test_rectification_aligns_rows_and_inverts_disparity(second_on_left):
    v1, v2 = two_views(second_on_left)
    pair = rectify_pair(v1, v2)
    X = np.random.default_rng(0).uniform(-1, 1, (200, 3))
    p1 = apply_homography(pair.H1, v1.project(X)[0])
    p2 = apply_homography(pair.H2, v2.project(X)[0])
    assert np.allclose(p1[:, 1], p2[:, 1], atol=1e-6)  # epipolar lines are rows
    d = p1[:, 0] - p2[:, 0]
    assert (d > 0).all()  # the second view is always on the right
    assert np.allclose(pair.disparity_to_points(p1[:, 0], p1[:, 1], d), X, atol=1e-6)


def test_rectification_rejects_forward_motion():
    v1 = View("a", "", K, *look_at(np.zeros(3), np.array([0.0, 0.0, 5.0])), 640, 480)
    v2 = View("b", "", K, *look_at(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 5.0])), 640, 480)
    assert rectify_pair(v1, v2) is None


def test_merge_depths_drops_contradictions():
    a = np.array([[1.0, 1.0, np.nan, np.nan]], np.float32)
    b = np.array([[1.005, 2.0, 3.0, np.nan]], np.float32)
    merged = merge_depths([a, b], tolerance=0.01)
    assert np.isclose(merged[0, 0], 1.0025) and np.isnan(merged[0, 1])  # agree / contradict
    assert merged[0, 2] == 3.0 and np.isnan(merged[0, 3])  # single support / no support


def test_voxel_downsample_averages_points_and_colours():
    xyz = np.array([[0.01, 0.0, 0.0], [0.03, 0.0, 0.0], [1.0, 1.0, 1.0]])
    rgb = np.array([[0, 0, 0], [100, 200, 50], [7, 7, 7]], np.uint8)
    out_xyz, out_rgb = voxel_downsample(xyz, rgb, voxel=0.1)
    assert len(out_xyz) == 2
    assert np.allclose(out_xyz[0], [0.02, 0.0, 0.0]) and out_rgb[0].tolist() == [50, 100, 25]


def test_densify_recovers_the_synthetic_room(tmp_path):
    rng = np.random.default_rng(0)
    planes = room_planes(rng, texture_size=1024)
    w, h = 640, 480
    f = 28 / 43.27 * np.hypot(w, h)
    Kr = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    views = []
    for k, (R, t) in enumerate(room_cameras(8)):
        path = tmp_path / f"view_{k}.png"
        cv2.imwrite(str(path), render_planes(Kr, R, t, planes, (w, h)))
        views.append(View(path.name, str(path), Kr, R, t, w, h))
    s = rng.random((2000, 2))  # stand-in for the sparse SfM points
    sparse = np.concatenate([o + s[:, :1] * a + s[:, 1:] * b for o, a, b, _ in planes])
    xyz, rgb, stats = densify(views, sparse, SfMConfig(dense_max_image_size=640, num_workers=2))
    ev = evaluate_dense(xyz, [(o, a, b) for o, a, b, _ in planes], ROOM)
    assert stats["num_views_with_depth"] == len(views) and len(xyz) == len(rgb) > 20000
    assert ev["accuracy_median"] < 0.005 * ROOM
    assert ev["inliers_1pct"] > 0.95
    assert ev["completeness_1pct"] > 0.5

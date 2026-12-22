import numpy as np
import pytest

from sfm.evaluation import rotation_angle
from sfm.geometry import (
    essential_from_fundamental,
    fundamental_8point,
    homography_dlt_batch,
    p3p_batch,
    pixel_to_normalized,
    pose_from_essential,
    project,
    sampson_distance,
    triangulate_dlt,
)
from sfm.ransac import _required_iterations, estimate_fundamental, estimate_homography, estimate_pose_pnp
from sfm.synthetic import look_at


def test_fundamental_8point_satisfies_epipolar_constraint(two_view):
    F = fundamental_8point(two_view["x1"], two_view["x2"])
    assert np.linalg.matrix_rank(F, tol=1e-8) == 2
    assert np.sqrt(sampson_distance(F, two_view["x1"], two_view["x2"])).max() < 1e-6


def test_fundamental_ransac_rejects_outliers(two_view):
    rng = np.random.default_rng(0)
    x1, x2 = two_view["x1"].copy(), two_view["x2"].copy()
    x1 += rng.normal(0, 0.5, x1.shape)
    x2 += rng.normal(0, 0.5, x2.shape)
    outliers = rng.choice(len(x1), 60, replace=False)
    x2[outliers] = rng.uniform(0, 640, (60, 2))
    F, mask = estimate_fundamental(x1, x2, threshold=1.5, rng=0)
    truth = np.ones(len(x1), bool)
    truth[outliers] = False
    assert (mask & truth).sum() / truth.sum() > 0.9  # recall
    assert (mask & ~truth).sum() <= 3  # (almost) no outliers accepted


def test_relative_pose_from_essential(two_view):
    K = two_view["K"]
    F = fundamental_8point(two_view["x1"], two_view["x2"])
    E = essential_from_fundamental(F, K, K)
    R, t, X, front = pose_from_essential(E, pixel_to_normalized(K, two_view["x1"]), pixel_to_normalized(K, two_view["x2"]))
    assert front.all()
    assert rotation_angle(R.T @ two_view["R"]) < 1e-4
    t_true = two_view["t"] / np.linalg.norm(two_view["t"])
    assert np.allclose(t, t_true, atol=1e-6)
    scale = np.linalg.norm(two_view["t"])  # triangulation is up to the unknown baseline length
    assert np.allclose(X * scale, two_view["X"], atol=1e-6)


def test_triangulation_recovers_points(two_view):
    K = two_view["K"]
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([two_view["R"], two_view["t"][:, None]])
    X = triangulate_dlt(P1, P2, pixel_to_normalized(K, two_view["x1"]), pixel_to_normalized(K, two_view["x2"]))
    assert np.allclose(X, two_view["X"], atol=1e-8)


@pytest.mark.parametrize("solver", ["p3p", "dlt"])
def test_pnp_ransac(two_view, solver):
    rng = np.random.default_rng(2)
    X, x = two_view["X"], two_view["x2"] + rng.normal(0, 0.5, two_view["x2"].shape)
    x[:40] = rng.uniform(0, 640, (40, 2))
    R, t, mask = estimate_pose_pnp(X, x, two_view["K"], threshold=3.0, rng=0, solver=solver)
    assert rotation_angle(R.T @ two_view["R"]) < 0.5
    assert np.linalg.norm(t - two_view["t"]) < 0.05 * np.linalg.norm(two_view["t"])
    assert mask[40:].mean() > 0.9 and mask[:40].sum() <= 2


def _p3p_problems(n, planar, rng):
    """Random poses with three visible points each (on the plane z = 0 if planar)."""
    problems = []
    for _ in range(n):
        C = rng.uniform(-1, 1, 3) + np.array([0.0, 0.0, -5.0])
        R, t = look_at(C, rng.uniform(-0.5, 0.5, 3) * [1, 1, 0], up=rng.normal(size=3))
        if planar:
            X = np.c_[rng.uniform(-2, 2, (3, 2)), np.zeros(3)]
        else:
            X = (np.c_[rng.uniform(-2, 2, (3, 2)), rng.uniform(3, 8, 3)] - t) @ R  # camera -> world
        problems.append((R, t, X))
    return problems


@pytest.mark.parametrize("planar", [False, True])
def test_p3p_recovers_pose(planar):
    problems = _p3p_problems(300, planar, np.random.default_rng(4))
    R_gt, t_gt, X = (np.stack(v) for v in zip(*problems))
    Xc = np.einsum("bij,bnj->bni", R_gt, X) + t_gt[:, None]
    Rs, ts, valid = p3p_batch(X, Xc / np.linalg.norm(Xc, axis=2, keepdims=True))
    err = np.linalg.norm(Rs - R_gt[:, None], axis=(2, 3)) + np.linalg.norm(ts - t_gt[:, None], axis=2)
    err = np.where(valid, err, np.inf)
    # all but near-degenerate configurations (double roots) are solved to numerical precision
    assert np.mean(err.min(axis=1) < 1e-6) > 0.98
    assert valid.sum(axis=1).max() <= 4


def test_pnp_ransac_on_planar_scene():
    """All scene points on one plane (e.g. a floor): the default P3P solver copes, the DLT does not."""
    rng = np.random.default_rng(5)
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    X = np.c_[rng.uniform(-3, 3, (200, 2)), np.zeros(200)]
    R, t = look_at(np.array([1.0, -6.0, -3.0]), np.zeros(3), up=(0, 0, -1))
    x = project(K, R, t, X)[0] + rng.normal(0, 0.5, (200, 2))
    x[:60] = rng.uniform(0, 640, (60, 2))
    R_est, t_est, mask = estimate_pose_pnp(X, x, K, threshold=3.0, rng=0)
    assert rotation_angle(R_est.T @ R) < 0.2 and np.linalg.norm(t_est - t) < 0.01 * np.linalg.norm(t)
    assert mask[60:].mean() > 0.95 and mask[:60].sum() <= 2
    R_dlt, _, mask_dlt = estimate_pose_pnp(X, x, K, threshold=3.0, rng=0, solver="dlt")
    assert R_dlt is None or mask_dlt.sum() < 0.5 * mask.sum() or rotation_angle(R_dlt.T @ R) > 1.0


def test_homography_on_plane():
    rng = np.random.default_rng(3)
    H_true = np.array([[1.1, 0.05, 20.0], [-0.03, 0.95, -10.0], [1e-4, 2e-4, 1.0]])
    x1 = rng.uniform(0, 640, (100, 2))
    xh = np.c_[x1, np.ones(100)] @ H_true.T
    x2 = xh[:, :2] / xh[:, 2:]
    H = homography_dlt_batch(x1[None], x2[None])[0]
    assert np.allclose(H / H[2, 2], H_true, atol=1e-6)
    x2[:20] = rng.uniform(0, 640, (20, 2))
    _, mask = estimate_homography(x1, x2, threshold=2.0, rng=0)
    assert mask[20:].all() and mask[:20].sum() <= 1


def test_required_iterations_handles_tiny_inlier_ratios():
    assert _required_iterations(1.0, 6, 0.999) == 1
    assert _required_iterations(0.5, 6, 0.999) == 439
    # 1 inlier among 2000 points: (1/2000)^6 underflows log(1 - p) to 0 without log1p
    assert _required_iterations(1 / 2000, 6, 0.999) > 10**18
    assert _required_iterations(0.0, 6, 0.999) == np.iinfo(np.int64).max


def test_project_behind_camera_is_negative_depth():
    _, z = project(np.eye(3), np.eye(3), np.zeros(3), np.array([[0.0, 0.0, -1.0]]))
    assert z[0] < 0

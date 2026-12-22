"""End-to-end test of geometric verification + incremental SfM on a synthetic scene."""

import numpy as np
import pytest
from conftest import K_SYN, make_scene
from scipy.spatial.transform import Rotation

from sfm.bundle_adjustment import refine_pose
from sfm.config import SfMConfig
from sfm.evaluation import evaluate_poses, rotation_angle
from sfm.matching import verify_pairs
from sfm.reconstruction import IncrementalSfM


def _run(focal_factor=1.0, **overrides):
    images, raw, gt_poses, _ = make_scene()
    for img in images:  # simulate a wrong focal-length prior
        img.K[0, 0] *= focal_factor
        img.K[1, 1] *= focal_factor
    cfg = SfMConfig(init_min_inliers=50, **overrides)
    geometries = verify_pairs(images, raw, cfg)
    rec = IncrementalSfM(images, geometries, cfg).run()
    est = {images[i].name: rec.poses[i] for i in rec.poses}
    gt = {img.name: pose for img, pose in zip(images, gt_poses)}
    return images, rec, evaluate_poses(est, gt)


def test_incremental_sfm_recovers_cameras():
    images, rec, ev = _run()
    summary = rec.summary()
    assert summary["num_registered"] == len(images)
    assert summary["num_points"] > 300
    assert summary["mean_reprojection_error"] < 1.0
    assert ev["rotation_error_mean_deg"] < 0.5
    assert ev["position_error_mean"] < 0.05  # scene radius ~1.5, cameras at distance 7


def test_focal_refinement_recovers_wrong_prior():
    true_focal = K_SYN[0, 0]
    images, rec, ev = _run(focal_factor=0.85, ba_refine_focal=True)
    assert len(rec.poses) == len(images)
    assert all(abs(K[0, 0] - true_focal) / true_focal < 0.01 for K in rec.K)
    assert rec.summary()["mean_reprojection_error"] < 1.0
    assert ev["rotation_error_mean_deg"] < 0.5


@pytest.mark.parametrize(
    ("growth", "expected"),
    [(1.3, [2, 3, 4, 6, 8, 8]), (0, [2, 8]), (1.0, [2, 3, 4, 5, 6, 7, 8, 8])],
)
def test_ba_schedule_follows_model_growth(growth, expected):
    """Global BA runs after initialisation, whenever the model grew by `ba_growth`, and at the end."""
    images, raw, _, _ = make_scene()
    cfg = SfMConfig(init_min_inliers=50, ba_growth=growth)
    sfm = IncrementalSfM(images, verify_pairs(images, raw, cfg), cfg)
    sfm.run()
    assert [b["num_registered"] for b in sfm.ba_log] == expected


def test_registration_refines_rough_pnp_hypothesis():
    """A coarse PnP pose with few inliers must be refined before the inlier threshold is applied."""
    images, raw, _, _ = make_scene()
    cfg = SfMConfig(init_min_inliers=50)
    sfm = IncrementalSfM(images, verify_pairs(images, raw, cfg), cfg)
    sfm._initialize()
    img, kps, pids = sfm._next_image()
    X, x, K = np.stack([sfm.rec.points[p].xyz for p in pids]), images[img].pts[kps], sfm.rec.K[img]
    R, t, inliers = sfm._solve_pnp(X, x, K)
    R_ref, _ = refine_pose(R, t, K, X[inliers], x[inliers], cfg.ba_loss, cfg.ba_loss_scale)
    # degrade the hypothesis: 1 degree rotation error and only 10 of its inliers (< pnp_min_inliers)
    R_rough = Rotation.from_rotvec([0.0, np.radians(1.0), 0.0]).as_matrix() @ R
    few = np.zeros_like(inliers)
    few[np.flatnonzero(inliers)[:10]] = True
    sfm._solve_pnp = lambda *args: (R_rough, t, few)
    assert sfm._register(img, kps, pids)
    assert rotation_angle(sfm.rec.poses[img][0].T @ R_ref) < 0.02
    assert sfm.history[-1]["inliers"] >= 0.9 * inliers.sum()


def test_opencv_pnp_baseline():
    images, rec, ev = _run(pnp_solver="opencv")
    assert len(rec.poses) == len(images)
    assert np.isfinite(ev["position_error_mean"]) and ev["rotation_error_mean_deg"] < 0.5

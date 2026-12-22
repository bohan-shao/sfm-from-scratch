"""Synthetic scenes with known ground truth for unit and integration tests."""

import numpy as np
import pytest

from sfm.features import ImageData
from sfm.geometry import project
from sfm.synthetic import look_at  # noqa: F401  (re-exported for the tests)

K_SYN = np.array([[600.0, 0.0, 319.5], [0.0, 600.0, 239.5], [0.0, 0.0, 1.0]])
W_SYN, H_SYN = 640, 480


def make_scene(n_points=500, n_views=8, noise=0.5, outlier_ratio=0.1, seed=0):
    """Random points in a box observed by cameras on an arc. Returns
    (images, raw_matches, gt_poses, X) where keypoints are shuffled per image."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.5, 1.5, (n_points, 3))
    poses, images, kp_of = [], [], []
    for k, a in enumerate(np.radians(np.linspace(-40, 40, n_views))):
        C = np.array([7 * np.sin(a), rng.uniform(-1.0, 1.0), -7 * np.cos(a)])
        R, t = look_at(C, np.zeros(3))
        uv, z = project(K_SYN, R, t, X)
        visible = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W_SYN) & (uv[:, 1] >= 0) & (uv[:, 1] < H_SYN)
        ids = rng.permutation(np.flatnonzero(visible))  # keypoint k observes point ids[k]
        lookup = np.full(n_points, -1)
        lookup[ids] = np.arange(len(ids))
        pts = uv[ids] + rng.normal(0, noise, (len(ids), 2))
        images.append(
            ImageData(
                name=f"view_{k:02d}.png", path="", width=W_SYN, height=H_SYN, K=K_SYN.copy(), pts=pts,
                desc=np.zeros((len(ids), 128), np.float32),
                colors=rng.integers(0, 255, (len(ids), 3)).astype(np.uint8), camera_key="synthetic",
            )
        )  # fmt: skip
        poses.append((R, t))
        kp_of.append(lookup)

    raw = {}
    for i in range(n_views):
        for j in range(i + 1, n_views):
            common = np.flatnonzero((kp_of[i] >= 0) & (kp_of[j] >= 0))
            m = np.stack([kp_of[i][common], kp_of[j][common]], axis=1)
            n_out = int(outlier_ratio * len(m))
            out = np.stack(
                [rng.integers(0, len(images[i].pts), n_out), rng.integers(0, len(images[j].pts), n_out)], axis=1
            )
            raw[(i, j)] = np.concatenate([m, out])
    return images, raw, poses, X


@pytest.fixture
def two_view():
    """Two cameras observing random points (noise-free)."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (200, 3)) + np.array([0, 0, 6])
    R1, t1 = np.eye(3), np.zeros(3)
    R2, t2 = look_at(np.array([1.5, 0.2, 0.3]), np.array([0.0, 0.0, 6.0]))
    x1, _ = project(K_SYN, R1, t1, X)
    x2, _ = project(K_SYN, R2, t2, X)
    return {"X": X, "R": R2, "t": t2, "x1": x1, "x2": x2, "K": K_SYN}

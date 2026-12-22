"""Evaluation against ground-truth camera poses (synthetic data)."""

from __future__ import annotations

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Similarity (s, R, t) minimising ||dst - (s R src + t)||^2 (Umeyama, PAMI 1991)."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / xs.var(axis=0).sum() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def rotation_angle(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


Poses = dict[str, tuple[np.ndarray, np.ndarray]]


def align_to_gt(est: Poses, gt: Poses):
    """Similarity (s, R, t) with X_gt = s R X_est + t, from the camera centres of common images."""
    names = sorted(set(est) & set(gt))
    if len(names) < 3:
        raise ValueError("Need at least 3 common registered images")
    C_est = np.array([-est[n][0].T @ est[n][1] for n in names])
    C_gt = np.array([-gt[n][0].T @ gt[n][1] for n in names])
    return names, C_est, C_gt, umeyama(C_est, C_gt)


def evaluate_poses(est: Poses, gt: Poses) -> dict:
    """Align estimated camera centres to ground truth with a similarity transform and report
    camera position errors (in ground-truth units) and orientation errors (degrees)."""
    names, C_est, C_gt, (s, Ra, ta) = align_to_gt(est, gt)
    pos_err = np.linalg.norm((s * C_est @ Ra.T + ta) - C_gt, axis=1)
    # X_gt = s Ra X_est + ta  =>  R_gt should equal R_est Ra^T
    rot_err = np.array([rotation_angle(gt[n][0].T @ est[n][0] @ Ra.T) for n in names])
    return {
        "num_common": len(names),
        "position_error_mean": float(pos_err.mean()),
        "position_error_median": float(np.median(pos_err)),
        "rotation_error_mean_deg": float(rot_err.mean()),
        "rotation_error_median_deg": float(np.median(rot_err)),
        "per_image": {n: {"position_error": float(p), "rotation_error_deg": float(r)}
                      for n, p, r in zip(names, pos_err, rot_err)},  # fmt: skip
    }


def distance_to_patches(points: np.ndarray, patches) -> np.ndarray:
    """Distance of every point to the nearest rectangle origin + s u + r v (s, r in [0, 1], u orthogonal to v)."""
    best = np.full(len(points), np.inf)
    for o, u, v in patches:
        o, u, v = (np.asarray(a, dtype=float) for a in (o, u, v))
        rel = points - o
        a = np.clip(rel @ u / (u @ u), 0.0, 1.0)
        b = np.clip(rel @ v / (v @ v), 0.0, 1.0)
        closest = o + a[:, None] * u + b[:, None] * v
        best = np.minimum(best, np.linalg.norm(points - closest, axis=1))
    return best


def evaluate_dense(points_gt: np.ndarray, patches, scene_size: float, spacing: float | None = None) -> dict:
    """Accuracy (distance of dense points to the true surfaces) and completeness (fraction of the
    true surfaces, sampled on a grid, that has a dense point within 1 % of the scene size)."""
    from scipy.spatial import cKDTree

    if len(points_gt) == 0:
        raise ValueError("No dense points to evaluate")
    dist = distance_to_patches(points_gt, patches)
    thr = 0.01 * scene_size
    spacing = spacing or 0.005 * scene_size
    samples = []
    for o, u, v in patches:
        o, u, v = (np.asarray(a, dtype=float) for a in (o, u, v))
        gs, gr = np.meshgrid(*(np.linspace(0, 1, int(np.linalg.norm(a) / spacing) + 1) for a in (u, v)))
        samples.append(o + gs.reshape(-1, 1) * u + gr.reshape(-1, 1) * v)
    near, _ = cKDTree(points_gt).query(np.concatenate(samples), distance_upper_bound=thr)
    return {
        "num_points": int(len(points_gt)),
        "accuracy_mean": float(dist.mean()),
        "accuracy_median": float(np.median(dist)),
        "accuracy_p90": float(np.percentile(dist, 90)),
        "inliers_1pct": float(np.mean(dist < thr)),
        "completeness_1pct": float(np.mean(np.isfinite(near))),
    }

"""Bundle adjustment with SciPy's sparse trust-region least squares.

Minimises the robust (soft-L1 by default) reprojection error

    sum_ij rho(|| pi(K_i, R_i, t_i, X_j) - x_ij ||^2)

over camera poses (axis-angle + translation), 3-D points and, optionally, one
focal length per physical camera. The Jacobian sparsity pattern is supplied so
that finite differences need only ~10 residual evaluations per iteration.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from .reconstruction import Reconstruction


def rotate_points(X: np.ndarray, rvecs: np.ndarray) -> np.ndarray:
    """Rotate X (N, 3) by axis-angle vectors (N, 3) or (3,) with Rodrigues' formula."""
    rvecs = np.broadcast_to(rvecs, X.shape)
    theta = np.linalg.norm(rvecs, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.nan_to_num(rvecs / theta)
    cos, sin = np.cos(theta), np.sin(theta)
    dot = np.sum(X * k, axis=1, keepdims=True)
    return cos * X + sin * np.cross(k, X) + dot * (1.0 - cos) * k


def refine_pose(R, t, K, X, x, loss="soft_l1", loss_scale=2.0, max_nfev=50):
    """Motion-only bundle adjustment of a single camera given fixed 3-D points."""
    f, c = np.array([K[0, 0], K[1, 1]]), K[:2, 2]

    def residuals(p):
        Xc = rotate_points(X, p[:3]) + p[3:]
        return (Xc[:, :2] / Xc[:, 2:3] * f + c - x).ravel()

    x0 = np.concatenate([Rotation.from_matrix(R).as_rotvec(), t])
    res = least_squares(residuals, x0, loss=loss, f_scale=loss_scale, max_nfev=max_nfev, method="trf")
    return Rotation.from_rotvec(res.x[:3]).as_matrix(), res.x[3:].copy()


def bundle_adjust(
    rec: Reconstruction,
    max_nfev: int = 50,
    loss: str = "soft_l1",
    loss_scale: float = 2.0,
    refine_focal: bool = False,
    fixed_images: tuple[int, ...] = (),
    scale_anchor: int | None = None,
) -> dict:
    """Jointly refine all registered cameras and 3-D points of ``rec`` in place."""
    pids, imgs, kps = rec.observations()
    if len(pids) == 0:
        return {}
    img_ids = np.array(sorted(rec.poses))
    cam_of = np.full(len(rec.images), -1)
    cam_of[img_ids] = np.arange(len(img_ids))
    pid_arr = np.array(sorted(rec.points))
    obs_cam, obs_pt = cam_of[imgs], np.searchsorted(pid_arr, pids)
    uv_obs = np.empty((len(pids), 2))
    for img in img_ids:
        sel = imgs == img
        uv_obs[sel] = rec.images[img].pts[kps[sel]]

    n_cams, n_pts = len(img_ids), len(pid_arr)
    cams0 = np.zeros((n_cams, 6))
    for k, img in enumerate(img_ids):
        R, t = rec.poses[img]
        cams0[k, :3], cams0[k, 3:] = Rotation.from_matrix(R).as_rotvec(), t
    X0 = np.stack([rec.points[p].xyz for p in pid_arr])
    pp = np.stack([rec.K[i][:2, 2] for i in img_ids])

    # Intrinsics: images with the same camera_key share one focal length
    if refine_focal:
        keys = {}
        group = np.array([keys.setdefault(rec.images[i].camera_key, len(keys)) for i in img_ids])
    else:
        group = np.arange(n_cams)
    f0 = np.array([np.mean([rec.K[i][0, 0] for i in img_ids[group == g]]) for g in range(group.max() + 1)])

    # Gauge: hold the fixed images and the largest translation component of the scale
    # anchor constant, removing the 7-dof similarity ambiguity (rotation, translation, scale).
    var = np.ones((n_cams, 6), dtype=bool)
    var[np.isin(img_ids, fixed_images)] = False
    if scale_anchor is not None and scale_anchor in rec.poses:
        k = cam_of[scale_anchor]
        var[k, 3 + np.argmax(np.abs(cams0[k, 3:]))] = False
    cam_col = np.full((n_cams, 6), -1)
    cam_col[var] = np.arange(var.sum())
    n_cam_par, n_pt_par = int(var.sum()), 3 * n_pts
    x0 = np.concatenate([cams0[var], X0.ravel()] + ([f0] if refine_focal else []))

    def unpack(x):
        cams = cams0.copy()
        cams[var] = x[:n_cam_par]
        X = x[n_cam_par : n_cam_par + n_pt_par].reshape(-1, 3)
        f = x[n_cam_par + n_pt_par :] if refine_focal else f0
        return cams, X, f

    def residuals(x):
        cams, X, f = unpack(x)
        cam = cams[obs_cam]
        Xc = rotate_points(X[obs_pt], cam[:, :3]) + cam[:, 3:]
        pred = f[group[obs_cam]][:, None] * Xc[:, :2] / Xc[:, 2:3] + pp[obs_cam]
        return (pred - uv_obs).ravel()

    # Jacobian sparsity: residual (u, v) of an observation depends on its camera, point and focal
    obs = np.arange(len(pids))
    rows, cols = [], []
    for r in (0, 1):
        for c in range(6):
            col = cam_col[obs_cam, c]
            rows.append(2 * obs[col >= 0] + r)
            cols.append(col[col >= 0])
        for c in range(3):
            rows.append(2 * obs + r)
            cols.append(n_cam_par + 3 * obs_pt + c)
        if refine_focal:
            rows.append(2 * obs + r)
            cols.append(n_cam_par + n_pt_par + group[obs_cam])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    sparsity = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(2 * len(pids), len(x0)))

    def mean_error(x):
        with np.errstate(all="ignore"):
            return float(np.nanmean(np.linalg.norm(residuals(x).reshape(-1, 2), axis=1)))

    start, err0 = time.perf_counter(), mean_error(x0)
    with np.errstate(all="ignore"):
        res = least_squares(
            residuals,
            x0,
            jac_sparsity=sparsity.tocsr(),
            x_scale="jac",
            loss=loss,
            f_scale=loss_scale,
            max_nfev=max_nfev,
            ftol=1e-6,
            method="trf",
            tr_options={"atol": 1e-12, "btol": 1e-12},  # accurate LSMR steps; default 1e-6 stalls BA
        )

    cams, X, f = unpack(res.x)
    for k, img in enumerate(img_ids):
        rec.poses[img] = (Rotation.from_rotvec(cams[k, :3]).as_matrix(), cams[k, 3:].copy())
    if refine_focal:  # also update not-yet-registered images taken with the same camera
        focal_of = {key: f[g] for key, g in keys.items()}
        for i, img in enumerate(rec.images):
            if img.camera_key in focal_of:
                rec.K[i][0, 0] = rec.K[i][1, 1] = focal_of[img.camera_key]
    for k, pid in enumerate(pid_arr):
        rec.points[pid].xyz = X[k].copy()

    return {
        "num_cameras": n_cams,
        "num_points": n_pts,
        "num_observations": len(pids),
        "mean_error_before": err0,
        "mean_error_after": mean_error(res.x),
        "nfev": int(res.nfev),
        "time_s": time.perf_counter() - start,
    }

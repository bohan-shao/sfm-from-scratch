"""Batched RANSAC and the robust estimators used by the pipeline.

Hypotheses are generated in batches and solved with one vectorised SVD, which
makes a pure-NumPy RANSAC fast enough for thousands of image pairs.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .bundle_adjustment import refine_pose
from .geometry import (
    apply_homography,
    fundamental_8point_batch,
    hartley_normalization,
    homography_dlt_batch,
    homography_transfer_error,
    p3p_batch,
    pixel_to_normalized,
    pnp_dlt_batch,
    sampson_distance,
    to_homogeneous,
)


def _required_iterations(inlier_ratio: float, sample_size: int, confidence: float) -> int:
    p_good = inlier_ratio**sample_size
    if p_good >= 1.0 - 1e-12:
        return 1
    # log1p keeps tiny probabilities representable; log(1 - p) rounds to 0 for p < ~1e-16
    denom = np.log1p(-p_good)
    if denom >= 0.0:
        return np.iinfo(np.int64).max
    return int(min(np.ceil(np.log(1.0 - confidence) / denom), np.iinfo(np.int64).max))


def ransac(
    n: int,
    sample_size: int,
    fit: Callable[[np.ndarray], np.ndarray],
    residuals: Callable[[np.ndarray], np.ndarray],
    threshold: float,
    confidence: float = 0.999,
    max_iters: int = 2000,
    rng: np.random.Generator | int | None = None,
    batch_size: int = 128,
    lo_iters: int = 2,
    refit: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
):
    """Generic batched RANSAC with adaptive stopping and local optimisation.

    fit(idx): idx (B, k) data indices -> batch of models (leading axis; a minimal solver may return
        several models per sample).
    residuals(models): -> (M, n) squared errors of every datum under every model.
    threshold: inlier threshold on the (non-squared) error.
    refit(model, inlier_mask): local optimisation of the best model; by default fit() on all inliers.
    Returns (best_model, inlier_mask); best_model is None on failure.
    """
    rng = np.random.default_rng(rng)
    empty = np.zeros(n, dtype=bool)
    if n < sample_size:
        return None, empty
    thr2 = threshold**2
    best_model, best_mask, best_count = None, empty, 0
    needed, done = max_iters, 0
    with np.errstate(all="ignore"):
        while done < needed:
            b = min(batch_size, needed - done)
            idx = np.argpartition(rng.random((b, n)), sample_size - 1, axis=1)[:, :sample_size]
            models = fit(idx)
            inliers = residuals(models) < thr2
            counts = inliers.sum(axis=1)
            k = int(np.argmax(counts))
            if counts[k] > best_count:
                best_model, best_mask, best_count = models[k], inliers[k], int(counts[k])
                needed = min(max_iters, _required_iterations(best_count / n, sample_size, confidence))
            done += b
        if best_model is None or best_count < sample_size:
            return None, empty
        # Local optimisation: re-fit on all inliers while the support does not shrink
        for _ in range(lo_iters):
            model = refit(best_model, best_mask) if refit else fit(np.flatnonzero(best_mask)[None])[0]
            mask = residuals(model[None])[0] < thr2
            if mask.sum() < best_count:
                break
            best_model, best_mask, best_count = model, mask, int(mask.sum())
    return best_model, best_mask


def estimate_fundamental(x1, x2, threshold=1.5, confidence=0.999, max_iters=2000, rng=None):
    """Robust F from pixel correspondences: normalised 8-point + RANSAC on the Sampson distance."""
    T1, T2 = hartley_normalization(x1), hartley_normalization(x2)
    x1n, x2n = apply_homography(T1, x1), apply_homography(T2, x2)

    def fit(idx):
        return T2.T @ fundamental_8point_batch(x1n[idx], x2n[idx]) @ T1

    return ransac(len(x1), 8, fit, lambda F: sampson_distance(F, x1, x2), threshold, confidence, max_iters, rng)


def estimate_homography(x1, x2, threshold=4.0, confidence=0.999, max_iters=2000, rng=None):
    """Robust homography (normalised DLT + RANSAC on the transfer error)."""
    T1, T2 = hartley_normalization(x1), hartley_normalization(x2)
    x1n, x2n = apply_homography(T1, x1), apply_homography(T2, x2)
    T2_inv = np.linalg.inv(T2)

    def fit(idx):
        return T2_inv @ homography_dlt_batch(x1n[idx], x2n[idx]) @ T1

    return ransac(
        len(x1), 4, fit, lambda H: homography_transfer_error(H, x1, x2), threshold, confidence, max_iters, rng
    )


def estimate_pose_pnp(X, x, K, threshold=4.0, confidence=0.999, max_iters=2000, rng=None, solver="p3p"):
    """Robust absolute pose from 2D-3D correspondences with RANSAC on the reprojection error.

    solver: "p3p" - minimal 3-point solver, the best pose is refined by motion-only least squares
            on its inliers; "dlt" - 6-point linear solver re-fitted on all inliers, which is
            degenerate when the points are (nearly) coplanar.
    X: (N, 3) world points, x: (N, 2) pixels. Returns (R, t, inlier_mask).
    """
    xn = pixel_to_normalized(K, x)

    def residuals(P):
        Xc = np.einsum("bij,nj->bni", P[:, :, :3], X) + P[:, None, :, 3]
        z = Xc[..., 2]
        px = (Xc[..., :2] / z[..., None]) @ K[:2, :2].T + K[:2, 2]
        return np.where(z > 0, np.sum((px - x) ** 2, axis=-1), np.inf)

    if solver == "p3p":
        rays = to_homogeneous(xn)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)

        def fit(idx):
            R, t, _ = p3p_batch(X[idx], rays[idx])
            return np.concatenate([R, t[..., None]], axis=-1).reshape(-1, 3, 4)  # up to 4 poses per sample

        def refit(P, mask):
            R, t = refine_pose(P[:, :3], P[:, 3], K, X[mask], x[mask])
            return np.concatenate([R, t[:, None]], axis=1)

        P, mask = ransac(len(X), 3, fit, residuals, threshold, confidence, max_iters, rng, batch_size=32, refit=refit)
    elif solver == "dlt":

        def fit(idx):
            R, t = pnp_dlt_batch(X[idx], xn[idx])
            return np.concatenate([R, t[:, :, None]], axis=2)  # (B, 3, 4)

        P, mask = ransac(len(X), 6, fit, residuals, threshold, confidence, max_iters, rng)
    else:
        raise ValueError(f"Unknown PnP solver: {solver}")
    if P is None:
        return None, None, mask
    return P[:, :3], P[:, 3], mask

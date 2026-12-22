"""Dense reconstruction (multi-view stereo) on top of the sparse SfM model.

For every registered view:

1. choose stereo partners whose triangulation angle is in a useful range,
2. rectify each pair with the known poses (own implementation of Fusiello, Trucco & Verri,
   "A compact algorithm for rectification of stereo pairs", MVA 2000),
3. compute a disparity map with semi-global matching (OpenCV StereoSGBM, a dense stereo matcher;
   it is the only library step here),
4. convert disparities into a depth map in the view's own image.

Depths are then kept only if they agree with the depth maps of neighbouring views (geometric
consistency) and fused on a voxel grid into a coloured point cloud.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .config import SfMConfig
from .geometry import ray_convergence_point
from .image_io import load_image

log = logging.getLogger(__name__)


@dataclass
class View:
    """A registered camera and its image, as needed for dense matching."""

    name: str
    path: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, X: np.ndarray):
        """Pixel coordinates (N, 2) and depths (N,) of world points X (N, 3)."""
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = (Xc[:, :2] / z[:, None]) @ self.K[:2, :2].T + self.K[:2, 2]
        return uv, z

    def backproject(self, u: np.ndarray, v: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """World points of pixels (u, v) with the given depths."""
        rays = np.stack([u, v, np.ones_like(u)], axis=1) @ np.linalg.inv(self.K).T
        return (rays * depth[:, None] - self.t) @ self.R

    def scaled(self, width: int, height: int) -> View:
        """The same camera for an image resized to (width, height)."""
        s = np.diag([width / self.width, height / self.height, 1.0])
        K = s @ self.K
        K[:2, 2] = (self.K[:2, 2] + 0.5) * [width / self.width, height / self.height] - 0.5  # pixel centres
        return replace(self, K=K, width=width, height=height)


def views_from_reconstruction(rec) -> list[View]:
    return [
        View(img.name, img.path, rec.K[i].copy(), *rec.poses[i], img.width, img.height)
        for i, img in enumerate(rec.images)
        if i in rec.poses
    ]


def views_from_cameras_json(path: str | Path, image_dir: str | Path | None = None) -> list[View]:
    """Registered views from an exported cameras.json; images are looked up in image_dir if given."""
    views = []
    for e in json.loads(Path(path).read_text()):
        if not e.get("registered"):
            continue
        if image_dir is not None:
            img_path = str(Path(image_dir) / e["image"])
        elif "path" in e:
            img_path = e["path"]
        else:
            raise ValueError(f"{path} stores no image paths; pass the image folder explicitly")
        views.append(View(e["image"], img_path, np.array(e["K"]), np.array(e["R"]), np.array(e["t"]),
                          e["width"], e["height"]))  # fmt: skip
    return views


# ---------------------------------------------------------------------------
# Rectification and disparity
# ---------------------------------------------------------------------------


@dataclass
class RectifiedPair:
    H1: np.ndarray  # pixel homography: original image 1 -> rectified image 1
    H2: np.ndarray
    K: np.ndarray  # intrinsics shared by both rectified cameras
    R: np.ndarray  # world -> rectified camera rotation, shared by both cameras
    C1: np.ndarray  # centre of camera 1; camera 2 sits at C1 + baseline * R[0]
    baseline: float
    size: tuple[int, int]  # rectified image (width, height)

    def disparity_to_points(self, u: np.ndarray, v: np.ndarray, d: np.ndarray) -> np.ndarray:
        """World points of rectified pixels (u, v) of image 1 with disparities d = x1 - x2 > 0."""
        f, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        z = f * self.baseline / d
        Xr = np.stack([(u - cx) * z / f, (v - cy) * z / f, z], axis=1)
        return self.C1 + Xr @ self.R


def rectify_pair(v1: View, v2: View, max_growth: float = 2.0) -> RectifiedPair | None:
    """Rectify two calibrated views: both get the rotation whose x axis is the baseline, so that
    epipolar lines become image rows and view 2 lies to the right (positive disparities).

    Returns None for degenerate pairs (baseline along the optical axis, or rectified images that
    would be much larger than the originals).
    """
    C1, C2 = v1.center, v2.center
    x = C2 - C1
    baseline = np.linalg.norm(x)
    y = np.cross(v1.R[2], x)
    if baseline < 1e-12 or np.linalg.norm(y) < 1e-6 * baseline:
        return None
    x, y = x / baseline, y / np.linalg.norm(y)
    R = np.stack([x, y, np.cross(x, y)])
    f = (v1.K[0, 0] + v1.K[1, 1] + v2.K[0, 0] + v2.K[1, 1]) / 4
    Kf = np.diag([f, f, 1.0])
    G = [Kf @ R @ v.R.T @ np.linalg.inv(v.K) for v in (v1, v2)]
    corners = []
    for g, v in zip(G, (v1, v2)):
        c = np.array([[-0.5, -0.5, 1], [v.width - 0.5, -0.5, 1], [v.width - 0.5, v.height - 0.5, 1], [-0.5, v.height - 0.5, 1]]) @ g.T
        if np.any(c[:, 2] <= 0):
            return None
        corners.append(c[:, :2] / c[:, 2:])
    corners = np.concatenate(corners)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    width, height = int(np.ceil(hi[0] - lo[0])), int(np.ceil(hi[1] - lo[1]))
    if width > max_growth * max(v1.width, v2.width) or height > max_growth * max(v1.height, v2.height):
        return None
    T = np.array([[1.0, 0.0, -lo[0]], [0.0, 1.0, -lo[1]], [0.0, 0.0, 1.0]])
    return RectifiedPair(T @ G[0], T @ G[1], T @ Kf, R, C1, baseline, (width, height))


def disparity_range(pair: RectifiedPair, points: np.ndarray, max_disparities: int):
    """SGBM (minDisparity, numDisparities) covering the sparse points seen by both rectified views."""
    Xr = (points - pair.C1) @ pair.R.T
    z = Xr[:, 2]
    f, cx, cy = pair.K[0, 0], pair.K[0, 2], pair.K[1, 2]
    w, h = pair.size
    ok = z > 1e-9
    u = f * Xr[ok, 0] / z[ok] + cx
    v = f * Xr[ok, 1] / z[ok] + cy
    d = f * pair.baseline / z[ok]
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (u - d >= 0)
    if inside.sum() < 20:
        return None
    lo, hi = np.percentile(d[inside], [2, 98])
    pad = 0.15 * (hi - lo) + 4
    dmin = int(np.floor(lo - pad))
    ndisp = int(np.ceil((hi + pad - dmin) / 16)) * 16
    return dmin, int(np.clip(ndisp, 16, max_disparities))


def local_contrast(gray: np.ndarray, window: int) -> np.ndarray:
    """Standard deviation of the intensities in a window around every pixel."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window))
    return np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, (window, window)) - mean * mean, 0.0))


def compute_disparity(left: np.ndarray, right: np.ndarray, dmin: int, ndisp: int, cfg: SfMConfig):
    """Semi-global matching on rectified grayscale images; returns (disparity, valid mask)."""
    b = cfg.dense_block_size
    sgbm = cv2.StereoSGBM_create(
        minDisparity=dmin, numDisparities=ndisp, blockSize=b, P1=8 * b * b, P2=32 * b * b, disp12MaxDiff=1,
        uniquenessRatio=cfg.dense_uniqueness, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )  # fmt: skip
    raw = sgbm.compute(left, right)
    return raw.astype(np.float32) / 16.0, raw > (dmin - 1) * 16


# ---------------------------------------------------------------------------
# Depth maps, consistency and fusion
# ---------------------------------------------------------------------------


def select_neighbours(views: list[View], points: np.ndarray, cfg: SfMConfig):
    """Stereo partners and consistency-check views of every view.

    The triangulation angle of a candidate is measured at the point the view looks at (its
    optical axis at the median depth of the visible sparse points). Partners must have a
    similar viewing direction and a baseline that is not along the optical axis.
    """
    C = np.stack([v.center for v in views])
    A = np.stack([v.R[2] for v in views])
    depths = []
    for v in views:
        uv, z = v.project(points)
        vis = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < v.width) & (uv[:, 1] >= 0) & (uv[:, 1] < v.height)
        depths.append(np.median(z[vis]) if vis.sum() >= 10 else np.nan)
    ideal = 0.5 * (cfg.dense_min_angle + cfg.dense_max_angle)
    stereo, check = [], []
    for i in range(len(views)):
        if not np.isfinite(depths[i]):
            stereo.append(np.zeros(0, int))
            check.append(np.zeros(0, int))
            continue
        look = C[i] + depths[i] * A[i]
        r = C - look
        cos = r @ r[i] / np.maximum(np.linalg.norm(r, axis=1) * np.linalg.norm(r[i]), 1e-12)
        angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        axis_angle = np.degrees(np.arccos(np.clip(A @ A[i], -1.0, 1.0)))
        base = C - C[i]
        along_axis = np.abs(base @ A[i]) / np.maximum(np.linalg.norm(base, axis=1), 1e-12)
        others = np.arange(len(views)) != i
        cand = np.flatnonzero(others & (axis_angle < 45) & (along_axis < 0.7)
                              & (angle >= cfg.dense_min_angle) & (angle <= cfg.dense_max_angle))  # fmt: skip
        stereo.append(cand[np.argsort(np.abs(angle[cand] - ideal))][: cfg.dense_neighbors])
        near = np.flatnonzero(others & (axis_angle < 60))
        check.append(near[np.argsort(angle[near])][: cfg.dense_check_views])
    return stereo, check, np.array(depths)


def _pair_depth(view: View, pair: RectifiedPair, img1, img2, points, cfg, roi) -> np.ndarray | None:
    """Depth map (NaN = unknown) in the original image of `view` from one rectified pair."""
    rng = disparity_range(pair, points, cfg.dense_max_disparities)
    if rng is None:
        return None
    w, h = pair.size
    gray = [cv2.cvtColor(cv2.warpPerspective(im, H, (w, h), flags=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
            for im, H in ((img1, pair.H1), (img2, pair.H2))]  # fmt: skip
    masks = [cv2.erode(cv2.warpPerspective(np.full(im.shape[:2], 255, np.uint8), H, (w, h)), np.ones((5, 5), np.uint8))
             for im, H in ((img1, pair.H1), (img2, pair.H2))]  # fmt: skip
    disp, valid = compute_disparity(gray[0], gray[1], *rng, cfg)
    # SGM fills textureless regions (sky, background) by smoothness: only trust textured pixels
    v, u = np.nonzero(valid & (masks[0] > 0) & (local_contrast(gray[0], cfg.dense_block_size + 2) >= cfg.dense_min_texture))
    d = disp[v, u]
    u2 = np.round(u - d).astype(int)
    keep = (d > 0) & (u2 >= 0) & (u2 < w)
    keep[keep] = masks[1][v[keep], u2[keep]] > 0
    X = pair.disparity_to_points(u[keep].astype(float), v[keep].astype(float), d[keep])
    if roi is not None:
        X = X[np.linalg.norm(X - roi[0], axis=1) < roi[1]]
    uv, z = view.project(X)
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (z > 0) & (ui >= 0) & (ui < view.width) & (vi >= 0) & (vi < view.height)
    ui, vi, z = ui[ok], vi[ok], z[ok]
    depth = np.full((view.height, view.width), np.nan, np.float32)
    order = np.argsort(-z)  # far first, so the nearest depth wins
    depth[vi[order], ui[order]] = z[order]
    return depth


def merge_depths(maps: list[np.ndarray], tolerance: float) -> np.ndarray:
    """Combine the depth maps of one view from several partners; contradicting pixels are dropped."""
    stack = np.stack(maps)
    valid = np.isfinite(stack)
    seen = valid.any(axis=0)
    med = np.full(stack.shape[1:], np.nan, np.float32)
    med[seen] = np.nanmedian(stack[:, seen], axis=0)  # no all-NaN columns, hence no warnings
    spread = np.where(valid, stack, -np.inf).max(axis=0) - np.where(valid, stack, np.inf).min(axis=0)
    med[seen & (spread > tolerance * med)] = np.nan
    return med


def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, voxel: float):
    """Average points (and colours) that fall into the same voxel."""
    if voxel <= 0 or len(xyz) == 0:
        return xyz, rgb
    idx = np.floor((xyz - xyz.min(axis=0)) / voxel).astype(np.int64)
    dims = idx.max(axis=0) + 1
    key = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    sums = [np.stack([np.bincount(inverse, a[:, k].astype(float)) for k in range(3)], axis=1) for a in (xyz, rgb)]
    return sums[0] / counts[:, None], (sums[1] / counts[:, None]).round().astype(np.uint8)


def densify(views: list[View], points: np.ndarray, cfg: SfMConfig):
    """Dense coloured point cloud from registered views and the sparse points.

    Returns (xyz, rgb, stats).
    """
    start = time.perf_counter()
    images = [load_image(v.path, cfg.dense_max_image_size)[0] for v in views]
    views = [v.scaled(img.shape[1], img.shape[0]) for v, img in zip(views, images)]
    C = np.stack([v.center for v in views])
    target = ray_convergence_point(C, np.stack([v.R[2] for v in views]))
    roi = None
    if target is not None and cfg.dense_roi_scale > 0:
        roi = (target, cfg.dense_roi_scale * np.median(np.linalg.norm(C - target, axis=1)))
        points = points[np.linalg.norm(points - roi[0], axis=1) < roi[1]]
    stereo, check, view_depths = select_neighbours(views, points, cfg)

    def depth_of(i):
        maps = []
        for j in stereo[i]:
            pair = rectify_pair(views[i], views[j])
            if pair is not None:
                d = _pair_depth(views[i], pair, images[i], images[j], points, cfg, roi)
                if d is not None:
                    maps.append(d)
        return merge_depths(maps, cfg.dense_depth_tolerance) if maps else None

    with ThreadPoolExecutor(max(1, cfg.num_workers)) as pool:
        depths = list(pool.map(depth_of, range(len(views))))
    t_depth = time.perf_counter() - start

    xyz, rgb, n_candidates = [], [], 0
    s = max(1, cfg.dense_stride)
    for i, (v, D) in enumerate(zip(views, depths)):
        if D is None:
            continue
        grid = np.zeros(D.shape, bool)
        grid[::s, ::s] = True
        vv, uu = np.nonzero(np.isfinite(D) & grid)
        X = v.backproject(uu.astype(float), vv.astype(float), D[vv, uu].astype(float))
        n_candidates += len(X)
        support = np.zeros(len(X), int)
        for m in check[i]:
            if depths[m] is None:
                continue
            uv, z = views[m].project(X)
            ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            inside = (z > 0) & (ui >= 0) & (ui < views[m].width) & (vi >= 0) & (vi < views[m].height)
            dm = np.full(len(X), np.nan)
            dm[inside] = depths[m][vi[inside], ui[inside]]
            with np.errstate(invalid="ignore"):
                support += np.abs(dm - z) < cfg.dense_depth_tolerance * z
        keep = support >= cfg.dense_min_consistent
        xyz.append(X[keep])
        rgb.append(images[i][vv[keep], uu[keep], ::-1])
    xyz = np.concatenate(xyz) if xyz else np.zeros((0, 3))
    rgb = np.concatenate(rgb) if rgb else np.zeros((0, 3), np.uint8)
    n_consistent = len(xyz)

    f = np.median([v.K[0, 0] for v in views])
    voxel = cfg.dense_voxel_px * np.nanmedian(view_depths) / f if np.isfinite(view_depths).any() else 0.0
    xyz, rgb = voxel_downsample(xyz, rgb, voxel)
    stats = {
        "num_views": len(views),
        "num_views_with_depth": int(sum(d is not None for d in depths)),
        "num_stereo_pairs": int(sum(len(s) for s in stereo)),
        "candidate_points": int(n_candidates),
        "consistent_points": int(n_consistent),
        "num_points": int(len(xyz)),
        "voxel_size": float(voxel),
        "roi_radius": float(roi[1]) if roi is not None else None,
        "depth_time_s": t_depth,
        "total_time_s": time.perf_counter() - start,
    }
    log.info(
        "Dense: %d/%d views with depth, %d pairs; %d candidates -> %d consistent -> %d points (%.0fs)",
        stats["num_views_with_depth"], len(views), stats["num_stereo_pairs"], n_candidates, n_consistent,
        len(xyz), stats["total_time_s"],
    )  # fmt: skip
    return xyz, rgb, stats

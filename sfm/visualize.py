"""Static figures of the reconstruction (for quick inspection and for the report)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .geometry import ray_convergence_point  # noqa: E402
from .reconstruction import Reconstruction  # noqa: E402


def _unit_perpendicular(v: np.ndarray, up: np.ndarray) -> np.ndarray | None:
    """Component of v orthogonal to up, normalised; None if v is (nearly) parallel to up."""
    w = v - (v @ up) * up
    n = np.linalg.norm(w)
    return w / n if n > 1e-6 else None


def _ground_normal(xyz, up, scale, rng, iters=1000, max_tilt=30.0, min_support=0.15) -> np.ndarray | None:
    """Normal (oriented like up) of the dominant near-horizontal plane, e.g. the ground; None if absent."""
    if len(xyz) < 100:
        return None
    pts = xyz[rng.choice(len(xyz), min(len(xyz), 5000), replace=False)]
    s = pts[rng.integers(0, len(pts), (iters, 3))]
    n = np.cross(s[:, 1] - s[:, 0], s[:, 2] - s[:, 0])
    norm = np.linalg.norm(n, axis=1)
    level = norm > 1e-12
    level[level] = np.abs(n[level] @ up) > np.cos(np.radians(max_tilt)) * norm[level]
    if not level.any():
        return None
    n, p0 = n[level] / norm[level, None], s[level, 0]
    thr = 0.01 * scale
    counts = (np.abs(n @ pts.T - np.sum(n * p0, axis=1)[:, None]) < thr).sum(axis=1)
    b = int(np.argmax(counts))
    if counts[b] < min_support * len(pts):
        return None
    inl = pts[np.abs((pts - p0[b]) @ n[b]) < thr]
    normal = np.linalg.svd(inl - inl.mean(axis=0), full_matrices=False)[2][2]
    return normal if normal @ up > 0 else -normal


def gravity_frame(rec: Reconstruction, xyz: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Rotation with rows (e1, e2, up): a level frame for plotting.

    The world frame of the reconstruction is the first camera's frame, which is usually
    tilted (the camera looks down at the object). Phones are held upright, so the mean of the
    cameras' up vectors (their -y axes) estimates the vertical; it is biased by a few degrees
    when the cameras look down, so if the points ``xyz`` contain a dominant near-horizontal plane
    (the ground) its normal is used instead. e1 is the main horizontal direction of the camera
    path and e2 = up x e1, so (e1, e2) is a top view seen from above.
    """
    order = sorted(rec.poses)
    R = np.stack([rec.poses[i][0] for i in order])
    up = -R[:, 1].mean(axis=0)
    up = up / np.linalg.norm(up) if np.linalg.norm(up) > 1e-6 else np.array([0.0, -1.0, 0.0])
    C = np.stack([rec.center(i) for i in order])
    if xyz is not None and len(xyz):
        scale = np.median(np.linalg.norm(C - C.mean(axis=0), axis=1))
        if scale <= 0:
            scale = np.median(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1))
        ground = _ground_normal(xyz, up, scale, np.random.default_rng(seed))
        if ground is not None:
            up = ground
    candidates = [np.linalg.svd(C - C.mean(axis=0), full_matrices=False)[2][0]] if len(C) > 1 else []
    candidates += [R[:, 2].mean(axis=0), np.eye(3)[0], np.eye(3)[2]]  # mean viewing direction, then any axis
    e1 = next(e for e in (_unit_perpendicular(c, up) for c in candidates) if e is not None)
    return np.stack([e1, np.cross(up, e1), up])


def _view_box(P: np.ndarray, C: np.ndarray, A: np.ndarray):
    """Axis limits (lo, hi) for points P, camera centres C and optical axes A in the level frame.

    If the optical axes converge (object-centric capture), the box is centred on the point closest
    to all axes and sized by the camera ring, so distant background does not shrink the object.
    Otherwise (e.g. a facade or forward motion) it covers the bulk of the points and the cameras.
    """
    target = ray_convergence_point(C, A)
    if target is not None:
        r = 1.3 * np.max(np.linalg.norm(C[:, :2] - target[:2], axis=1))
        inside = (np.abs(P[:, :2] - target[:2]) < r).all(axis=1)
        z = np.concatenate([P[inside, 2], C[:, 2]])
        lo = np.array([target[0] - r, target[1] - r, min(np.percentile(z, 1), C[:, 2].min())])
        hi = np.array([target[0] + r, target[1] + r, max(np.percentile(z, 99), C[:, 2].max())])
    else:
        both = np.concatenate([P, C])
        lo = np.minimum(np.percentile(both, 1, axis=0), C.min(axis=0))
        hi = np.maximum(np.percentile(both, 99, axis=0), C.max(axis=0))
    margin = 0.05 * (hi - lo)
    return lo - margin, hi + margin


def render_points(xyz, rgb, K, R, t, width: int, height: int, radius: int = 1, background: int = 255) -> np.ndarray:
    """Z-buffered splatting of coloured points into a pinhole camera; returns an RGB image.

    Each point covers a (2 radius - 1)^2 pixel square; nearer points win.
    """
    Xc = xyz @ R.T + t
    z = Xc[:, 2]
    ok = z > 1e-9
    uv = (Xc[ok, :2] / z[ok, None]) @ K[:2, :2].T + K[:2, 2]
    u, v, z, c = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int), z[ok], rgb[ok]
    offsets = [(du, dv) for du in range(-radius + 1, radius) for dv in range(-radius + 1, radius)]
    u = np.concatenate([u + du for du, _ in offsets])
    v = np.concatenate([v + dv for _, dv in offsets])
    z, c = np.tile(z, len(offsets)), np.tile(c, (len(offsets), 1))
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    order = np.argsort(-z[inside], kind="stable")  # far first, so near points overwrite them
    img = np.full((height, width, 3), background, np.uint8)
    img[v[inside][order], u[inside][order]] = c[inside][order]
    return img


def plot_dense_comparison(views, sparse, dense, path: str | Path, n_views: int = 3, max_size: int = 800) -> None:
    """Photo | sparse cloud | dense cloud rendered from evenly spaced registered views.

    views: objects with name, path, K, R, t, width, height and scaled() (sfm.dense.View);
    sparse, dense: (xyz, rgb) tuples.
    """
    from .image_io import load_image

    order = sorted(range(len(views)), key=lambda i: views[i].name)
    picks = list(dict.fromkeys(order[k] for k in np.linspace(0, len(order) - 1, n_views).round().astype(int)))
    v0 = views[picks[0]]
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 4 * len(picks) * v0.height / v0.width), squeeze=False)
    titles = ("Photo", f"Sparse SfM ({len(sparse[0])} points)", f"Dense ({len(dense[0])} points)")
    for row, i in enumerate(picks):
        v = views[i]
        s = min(1.0, max_size / max(v.width, v.height))
        vs = v.scaled(round(v.width * s), round(v.height * s))
        photo = load_image(v.path, max(vs.width, vs.height))[0][:, :, ::-1]
        panels = [photo] + [render_points(*cloud, vs.K, vs.R, vs.t, vs.width, vs.height, radius=r)
                            for cloud, r in ((sparse, 2), (dense, 1))]  # fmt: skip
        for col, img in enumerate(panels):
            axes[row, col].imshow(img)
            axes[row, col].set_axis_off()
            if row == 0:
                axes[row, col].set_title(titles[col])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_reconstruction(rec: Reconstruction, path: str | Path, max_points: int = 30000, seed: int = 0) -> None:
    """3-D, top and side views of points and cameras in a gravity-aligned frame (see gravity_frame)."""
    xyz, rgb = rec.point_cloud()
    order = sorted(rec.poses)  # image (capture) order
    centers = np.array([rec.center(i) for i in order]).reshape(-1, 3)
    axes = np.array([rec.poses[i][0][2] for i in order]).reshape(-1, 3)  # optical axes in world frame

    F = gravity_frame(rec, xyz, seed)
    P, C, A = xyz @ F.T, centers @ F.T, axes @ F.T
    lo, hi = _view_box(P, C, A)
    keep = np.flatnonzero(((P >= lo) & (P <= hi)).all(axis=1))  # 3-D axes do not clip points
    if len(keep) > max_points:
        keep = np.random.default_rng(seed).choice(keep, max_points, replace=False)
    P, colors = P[keep], rgb[keep] / 255.0
    arrow = 0.05 * np.max(hi - lo)

    fig = plt.figure(figsize=(19, 6.5))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.scatter(*P.T, c=colors, s=0.5, linewidths=0)
    ax.scatter(*C.T, c="red", s=8)
    ax.quiver(*C.T, *(A * arrow).T, color="red", linewidth=0.8)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_title(f"{len(rec.poses)} cameras, {len(rec.points)} points")

    for k, (i, j, title) in enumerate([(0, 1, "Top view (camera path in red)"), (0, 2, "Side view")]):
        ax2 = fig.add_subplot(1, 3, k + 2)
        ax2.scatter(P[:, i], P[:, j], c=colors, s=0.5, linewidths=0)
        ax2.plot(C[:, i], C[:, j], "r.-" if j == 1 else "r.", markersize=4, linewidth=0.6)
        ax2.quiver(C[:, i], C[:, j], A[:, i] * arrow, A[:, j] * arrow, color="red", width=0.002,
                   angles="xy", scale_units="xy", scale=1)  # fmt: skip
        ax2.set_xlim(lo[i], hi[i])
        ax2.set_ylim(lo[j], hi[j])
        ax2.set_aspect("equal")
        ax2.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

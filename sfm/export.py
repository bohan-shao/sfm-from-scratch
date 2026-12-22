"""Export of the sparse model: PLY point clouds, camera JSON and COLMAP text format."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .image_io import load_image
from .reconstruction import Reconstruction


def write_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Binary little-endian PLY readable by MeshLab, CloudCompare and Open3D."""
    vertex = np.empty(
        len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    )
    vertex["x"], vertex["y"], vertex["z"] = np.asarray(xyz, dtype=np.float32).T
    vertex["red"], vertex["green"], vertex["blue"] = np.asarray(rgb, dtype=np.uint8).T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        vertex.tofile(f)


def read_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a point cloud written by write_ply; returns (xyz, rgb)."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").splitlines()
    n = int(next(line for line in header if line.startswith("element vertex")).split()[-1])
    dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    v = np.frombuffer(data, dtype=dtype, count=n, offset=end)
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(float), np.stack([v["red"], v["green"], v["blue"]], axis=1)


def camera_frustum_points(K, R, t, width, height, depth, samples=25) -> np.ndarray:
    """Points sampled along the edges of a camera frustum (for viewing cameras in PLY viewers)."""
    corners_px = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], dtype=float)
    corners = (corners_px @ np.linalg.inv(K).T) * depth
    C = np.zeros(3)
    edges = [(C, c) for c in corners] + [(corners[k], corners[(k + 1) % 4]) for k in range(4)]
    s = np.linspace(0.0, 1.0, samples)[:, None]
    pts_cam = np.concatenate([a + s * (b - a) for a, b in edges])
    return (pts_cam - t) @ R  # camera -> world: R^T (X_c - t)


def export_model(rec: Reconstruction, out_dir: str | Path) -> dict:
    """Write points.ply, cameras.ply, scene.ply (both) and cameras.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xyz, rgb = rec.point_cloud()
    write_ply(out_dir / "points.ply", xyz, rgb)

    scale = np.median(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)) if len(xyz) else 1.0
    frusta = [
        camera_frustum_points(rec.K[i], *rec.poses[i], rec.images[i].width, rec.images[i].height, 0.05 * scale)
        for i in sorted(rec.poses)
    ]
    cam_xyz = np.concatenate(frusta) if frusta else np.zeros((0, 3))
    cam_rgb = np.tile(np.array([255, 0, 0], np.uint8), (len(cam_xyz), 1))
    write_ply(out_dir / "cameras.ply", cam_xyz, cam_rgb)
    write_ply(out_dir / "scene.ply", np.concatenate([xyz, cam_xyz]), np.concatenate([rgb, cam_rgb]))

    cameras = []
    for i, img in enumerate(rec.images):
        entry = {"image": img.name, "path": img.path, "registered": i in rec.poses, "width": img.width,
                 "height": img.height, "K": rec.K[i].tolist()}  # fmt: skip
        if i in rec.poses:
            R, t = rec.poses[i]
            entry.update(R=R.tolist(), t=t.tolist(), center=rec.center(i).tolist())
        cameras.append(entry)
    with open(out_dir / "cameras.json", "w") as f:
        json.dump(cameras, f, indent=1)
    return {"points": str(out_dir / "points.ply"), "scene": str(out_dir / "scene.ply")}


def export_colmap(rec: Reconstruction, out_dir: str | Path, max_image_size: int) -> Path:
    """Write the model in COLMAP text format (+ resized images) for viewing in the COLMAP GUI
    or as input to an external multi-view stereo step.

    COLMAP puts the centre of the top-left pixel at (0.5, 0.5), OpenCV at (0, 0).
    """
    out_dir = Path(out_dir)
    sparse, image_dir = out_dir / "sparse" / "0", out_dir / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    registered = sorted(rec.poses)

    with open(sparse / "cameras.txt", "w") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for i in registered:
            K, img = rec.K[i], rec.images[i]
            f.write(f"{i + 1} PINHOLE {img.width} {img.height} {K[0, 0]} {K[1, 1]} {K[0, 2] + 0.5} {K[1, 2] + 0.5}\n")

    with open(sparse / "images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for i in registered:
            R, t = rec.poses[i]
            qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
            f.write(f"{i + 1} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} {i + 1} {rec.images[i].name}\n")
            pts, ids = rec.images[i].pts + 0.5, rec.kp2pt[i]
            f.write(" ".join(f"{x:.2f} {y:.2f} {p + 1 if p >= 0 else -1}" for (x, y), p in zip(pts, ids)) + "\n")

    pids, imgs, kps = rec.observations()
    err = rec.observation_errors(pids, imgs, kps)
    uniq, inverse = np.unique(pids, return_inverse=True)
    sums = np.bincount(inverse, weights=err, minlength=len(uniq))
    counts = np.bincount(inverse, minlength=len(uniq))
    mean_err = dict(zip(uniq.tolist(), (sums / np.maximum(counts, 1)).tolist()))
    with open(sparse / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for pid, p in rec.points.items():
            track = " ".join(f"{i + 1} {k}" for i, k in p.track.items())
            f.write(f"{pid + 1} {p.xyz[0]} {p.xyz[1]} {p.xyz[2]} {p.color[0]} {p.color[1]} {p.color[2]} "
                    f"{mean_err[pid]:.4f} {track}\n")  # fmt: skip

    for i in registered:
        img, _ = load_image(rec.images[i].path, max_image_size)
        cv2.imwrite(str(image_dir / rec.images[i].name), img)
    return out_dir

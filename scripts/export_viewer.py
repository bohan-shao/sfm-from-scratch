"""Export a level, cropped preview of an object-centric reconstruction for the web."""

import argparse
import json
from pathlib import Path

import numpy as np

from sfm import Reconstruction
from sfm.export import read_ply
from sfm.geometry import ray_convergence_point
from sfm.visualize import gravity_frame


def export(model, out, clips):
    entries = sorted(json.loads((model / "cameras.json").read_text()), key=lambda c: c["image"])
    views = [v for v in entries if v["registered"]]
    rec = Reconstruction([])
    rec.poses = {i: (np.array(v["R"]), np.array(v["t"]).reshape(3)) for i, v in enumerate(views)}
    xyz, rgb = read_ply(model / "points.ply")
    frame = gravity_frame(rec, xyz)
    rotations = np.stack([r for r, _ in rec.poses.values()]) @ frame.T
    centers = np.stack([rec.center(i) for i in rec.poses]) @ frame.T
    origin = ray_convergence_point(centers, rotations[:, 2])
    if origin is None:
        # A forward-facing sequence may have nearly parallel optical axes.
        # Fit the cameras and the central 98 percent of the sparse cloud.
        leveled = xyz @ frame.T
        origin = np.median(leveled, axis=0)
        scale = max(np.percentile(np.linalg.norm(leveled - origin, axis=1), 98),
                    np.max(np.linalg.norm(centers - origin, axis=1)))
    else:
        scale = np.median(np.linalg.norm(centers[:, :2] - origin[:2], axis=1))
    if not np.isfinite(scale) or scale < 1e-10:
        raise ValueError("Cannot scale a degenerate reconstruction")
    centers = (centers - origin) / scale
    print("centers", centers.min(0), centers.max(0))
    summary = json.loads((model / "stats.json").read_text())["summary"]
    poses = []
    groups = {}
    for v, c, r in zip(views, centers, rotations):
        # Preserve clip boundaries without including any filenames or paths.
        key = v["image"].split("_")[0] if clips else ""
        group = groups.setdefault(key, len(groups))
        k = np.array(v["K"])
        fov = [v["width"] / (2 * k[0, 0]), v["height"] / (2 * k[1, 1])]
        poses.append(dict(c=c.round(6).tolist(), r=r.round(6).tolist(), fov=fov, group=group))
    meta = dict(poses=poses, images=len(entries), error=round(summary["mean_reprojection_error"], 3))
    out.parent.mkdir(parents=True, exist_ok=True)
    for layer in ("sparse", "dense"):
        if layer == "dense":
            xyz, rgb = read_ply(model / "dense.ply")
        points = (xyz @ frame.T - origin) / scale
        mask = (np.linalg.norm(points[:, :2], axis=1) <= 1.08) & (np.abs(points[:, 2]) < 1.35)
        ids = np.flatnonzero(mask)
        if not len(ids):
            raise ValueError(f"No {layer} points inside the preview bounds")
        print(layer, len(points), len(ids), np.percentile(points[ids, 2], [1, 10, 50, 95, 99]))
        if len(ids) > 320_000:
            ids = np.random.default_rng(42).choice(ids, 320_000, replace=False)
        # Separate position and colour buffers. One point occupies nine bytes.
        packed = np.rint(points[ids] * 20000).astype("<i2").tobytes() + rgb[ids].tobytes()
        out.with_suffix(f".{layer}.bin").write_bytes(packed)
        meta[layer] = dict(total=len(points), shown=len(ids))
        if layer == "dense":
            meta["floor"] = round(float(np.percentile(points[ids, 2], 2)), 4)
    out.with_suffix(".json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path, help="Output path prefix, e.g. docs/scenes/hydrant")
    parser.add_argument("--clips", action="store_true", help="Split clips by the prefix before the first underscore")
    args = parser.parse_args()
    export(args.model, args.out, args.clips)
